"""ONNX detector lifecycle for the tracking desktop app."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Any

import cv2
import numpy as np

from .models import ModelRegistry
from .runtime import RuntimeChoice, open_onnx
from .schema import Detection, DetectionResult, Frame, ModelMetadata


class BaseDetector(ABC):
    def __init__(self, model: ModelMetadata, registry: ModelRegistry, device: str = "auto",
                 fallback: tuple[str, ...] = ("cpu",)) -> None:
        self.model = model
        self.registry = registry
        self.device = device
        self.fallback = fallback
        self.runtime_choice: RuntimeChoice | None = None
        self.loaded = False
        self.load_ms = 0.0

    @abstractmethod
    def load(self) -> None: ...

    def preprocess(self, frame: Frame) -> Any:
        return frame.image

    @abstractmethod
    def predict(self, input_data: Any) -> Any: ...

    @abstractmethod
    def postprocess(self, raw: Any, frame: Frame) -> DetectionResult: ...

    def detect(self, frame: Frame) -> DetectionResult:
        if not self.loaded:
            load_start = time.perf_counter()
            self.load()
            self.load_ms = (time.perf_counter() - load_start) * 1000
        start = time.perf_counter()
        result = self.postprocess(self.predict(self.preprocess(frame)), frame)
        return replace(result, latency_ms=(time.perf_counter() - start) * 1000)

    def close(self) -> None:
        self.loaded = False


class OnnxDetector(BaseDetector):
    """ONNX Runtime for decoded Nx6 output or Ultralytics YOLO head output."""

    def load(self) -> None:
        if self.model.runtime != "onnxruntime":
            raise ValueError("ONNX adapter requires onnxruntime")
        self.session, self.runtime_choice = open_onnx(str(self.registry.path(self.model.model_id)),
                                                      self.device, self.fallback)
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError("ONNX adapter requires exactly one image input")
        self.input_name = inputs[0].name
        self.loaded = True

    def preprocess(self, frame: Frame) -> np.ndarray:
        height, width = self.model.input_size
        image = frame.image
        resize = self.model.preprocess.get("resize", "letterbox")
        if resize == "native":
            # Torchvision's transform resizes internally and restores the original coordinates.
            self._transform = (1.0, 0, 0)
            return cv2.dnn.blobFromImage(image, 1 / 255.0, swapRB=True)
        if resize == "stretch":
            sx, sy = width / image.shape[1], height / image.shape[0]
            self._transform = (np.array([sx, sy, sx, sy], np.float32), 0, 0)
            return cv2.dnn.blobFromImage(image, 1 / 255.0, (width, height), swapRB=True)
        if resize != "letterbox":
            raise ValueError(f"Unknown resize mode: {resize}")
        scale = min(width / image.shape[1], height / image.shape[0])
        scaled_w, scaled_h = round(image.shape[1] * scale), round(image.shape[0] * scale)
        resized = cv2.resize(image, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
        pad_x, pad_y = (width - scaled_w) // 2, (height - scaled_h) // 2
        canvas = cv2.copyMakeBorder(resized, pad_y, height - scaled_h - pad_y, pad_x, width - scaled_w - pad_x,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        self._transform = (scale, pad_x, pad_y)
        # One pass for BGR->RGB, HWC->NCHW, float32 and /255.
        return cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)

    def predict(self, input_data: np.ndarray) -> list[np.ndarray]:
        return self.session.run(None, {self.input_name: input_data})

    def _original(self, boxes: np.ndarray, frame: Frame) -> np.ndarray:
        """Map (N, 4) input xyxy boxes to clipped original-image coordinates."""
        scale, pad_x, pad_y = self._transform
        boxes = (boxes - np.array([pad_x, pad_y, pad_x, pad_y], np.float32)) / scale
        np.clip(boxes[:, 0::2], 0, frame.meta.original_width, out=boxes[:, 0::2])
        np.clip(boxes[:, 1::2], 0, frame.meta.original_height, out=boxes[:, 1::2])
        return boxes

    def _nms(self, boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, threshold: float) -> np.ndarray:
        """Indices kept by NMS. Class-wise NMS offsets each class so boxes of different classes never overlap."""
        if not len(boxes):
            return np.zeros(0, dtype=int)
        iou = float(self.model.postprocess.get("iou", 0.7))
        offsets = 0.0 if self.model.postprocess.get("agnostic_nms") else class_ids[:, None] * 8192.0
        shifted = boxes + offsets
        rectangles = np.column_stack((shifted[:, :2], shifted[:, 2:] - shifted[:, :2])).tolist()
        kept = cv2.dnn.NMSBoxes(rectangles, scores.tolist(), threshold, iou)
        return np.asarray(kept, dtype=int).reshape(-1)

    def postprocess(self, raw: list[np.ndarray], frame: Frame) -> DetectionResult:
        if not raw:
            raise ValueError("ONNX model returned no outputs")
        format_name = self.model.postprocess.get("format", "decoded_nx6")
        threshold = float(self.model.postprocess.get("conf", 0.25))
        keep_classes = self.model.postprocess.get("keep_classes")
        if format_name == "decoded_nx6":
            rows = np.asarray(raw[0], dtype=np.float32).reshape(-1, 6)
            rows = rows[rows[:, 4] >= threshold]
            class_ids = rows[:, 5].astype(int)
            unmapped = [c for c, original in zip(class_ids, rows[:, 5]) if c != original or c not in self.model.classes]
            if unmapped:
                raise ValueError(f"unmapped ONNX class: {unmapped[0]}")
            boxes, scores = self._original(rows[:, :4].copy(), frame), rows[:, 4]
            keep = np.arange(len(rows))
        elif format_name == "ultralytics_yolo":
            output = np.asarray(raw[0])
            if output.ndim != 3 or output.shape[0] != 1:
                raise ValueError("expected YOLO output (1,4+classes,N)")
            output = output[0]
            if output.shape[0] != 4 + len(self.model.classes):
                raise ValueError("YOLO output class count differs from model metadata")
            native_ids = np.array(sorted(self.model.classes))
            class_scores = output[4:]
            if keep_classes is not None:
                # Filter before NMS so a dropped class cannot suppress a kept one.
                allowed = np.isin(native_ids, list(keep_classes))
                class_scores = np.where(allowed[:, None], class_scores, 0)
            cls_index = class_scores.argmax(axis=0)
            scores = class_scores[cls_index, np.arange(class_scores.shape[1])]
            candidates = scores >= threshold
            xywh = output[:4, candidates].T
            scores, class_ids = scores[candidates], native_ids[cls_index[candidates]]
            boxes = np.concatenate((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), axis=1)
            boxes = self._original(boxes, frame)
            valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes, scores, class_ids = boxes[valid], scores[valid], class_ids[valid]
            keep = self._nms(boxes, scores, class_ids, threshold)
        else:
            raise ValueError(f"unknown ONNX output format: {format_name}")
        detections = []
        for index in keep:
            box, class_id = boxes[index], int(class_ids[index])
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            if keep_classes is not None and class_id not in keep_classes:
                continue
            detections.append(Detection(tuple(float(v) for v in box), float(scores[index]), class_id,
                                        self.model.classes[class_id], self.model.model_id))
        return DetectionResult(frame.meta, tuple(detections), self.model.model_id)

    def close(self) -> None:
        if hasattr(self, "session"):
            del self.session
        super().close()


def build_detector(model_id: str, registry: ModelRegistry, device: str = "auto",
                   fallback: tuple[str, ...] = ("cpu",)) -> BaseDetector:
    model = registry.get(model_id)
    if model.runtime != "onnxruntime":
        raise ValueError("The tracking app requires an ONNX Runtime detector")
    return OnnxDetector(model, registry, device, fallback)
