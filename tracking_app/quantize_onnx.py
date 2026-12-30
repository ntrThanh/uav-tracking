"""Post-training static quantization of the app's YOLO ONNX models, and a fidelity check.

W8A16 here follows ONNX Runtime's naming: int8 weights (symmetric, per channel) and
int16 activations (asymmetric, per tensor) in QDQ format. Opset 17 has no 16-bit
QuantizeLinear, so the model uses the com.microsoft Q/DQ contrib ops.

Calibration inputs go through the app's own letterbox, so the observed activation ranges
match inference. The YOLO decode (DFL, anchor arithmetic and the final concat of boxes
and scores) stays in float: one scale cannot cover box coordinates up to 640 and class
scores in [0, 1] at once.

Subcommands:
  calib     extract calibration and evaluation images from local videos (vehicle frames,
            and vehicle crops for the plate model, as TrackROIDetector feeds it)
  quantize  quantize one catalog model
  compare   compare a quantized model with its float model: detection agreement and latency
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from tracking_app.config import CATALOG, Settings
from tracking_app.engine.detectors import OnnxDetector
from tracking_app.engine.models import ModelRegistry
from tracking_app.engine.schema import Frame, FrameMetadata

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def _catalog_model(model_id: str):
    registry = ModelRegistry.from_json(CATALOG)
    return registry, registry.get(model_id)


def _frame(image: np.ndarray) -> Frame:
    h, w = image.shape[:2]
    return Frame(image, FrameMetadata("quant", 0, 0.0, w, h))


def _images(directory: Path, limit: int | None = None) -> list[Path]:
    paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"no images in {directory}")
    return paths[:limit] if limit else paths


# --------------------------------------------------------------------------- calib

def _sample_frames(videos: list[Path], per_video: int, split: float, seed: int):
    """Yield (video, index, image, is_eval). Calibration frames come from the first part of
    each video and evaluation frames from the rest, so the two sets never share a scene moment."""
    rng = random.Random(seed)
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            continue
        boundary = int(total * split)
        n_eval = max(1, round(per_video * (1 - split)))
        n_calib = per_video - n_eval
        picks = [(i, False) for i in sorted(rng.sample(range(boundary), min(n_calib, boundary)))]
        picks += [(i, True) for i in sorted(rng.sample(range(boundary, total), min(n_eval, total - boundary)))]
        for index, is_eval in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = cap.read()
            if ok:
                yield video, index, image, is_eval
        cap.release()


def calib(args: argparse.Namespace) -> None:
    out = Path(args.output)
    dirs = {name: out / name for name in ("vehicle_calib", "vehicle_eval", "plate_calib", "plate_eval")}
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    registry, model = _catalog_model(args.vehicle_model)
    names = {n.strip() for n in args.vehicle_classes.split(",")}
    keep = sorted(i for i, n in model.classes.items() if n in names)
    registry = ModelRegistry(registry.base_dir)
    registry.register(replace(model, postprocess={**model.postprocess, "conf": 0.35, "keep_classes": keep}))
    detector = OnnxDetector(registry.get(model.model_id), registry)
    counts = dict.fromkeys(dirs, 0)
    for video, index, image, is_eval in _sample_frames([Path(v) for v in args.videos], args.per_video,
                                                       args.split, args.seed):
        stem = f"{video.stem[:40]}_{index:06d}"
        frames_dir = dirs["vehicle_eval" if is_eval else "vehicle_calib"]
        cv2.imwrite(str(frames_dir / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        counts[frames_dir.name] += 1
        crops_dir = dirs["plate_eval" if is_eval else "plate_calib"]
        for k, det in enumerate(detector.detect(_frame(image)).detections):
            x1, y1, x2, y2 = (int(v) for v in det.bbox)
            if min(x2 - x1, y2 - y1) < 32:  # Same minimum as the app's plate pass.
                continue
            cv2.imwrite(str(crops_dir / f"{stem}_{k:02d}.jpg"), image[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 95])
            counts[crops_dir.name] += 1
    print(json.dumps(counts))


# ------------------------------------------------------------------------ quantize

class _LetterboxReader:
    """CalibrationDataReader that feeds images through the app's letterbox."""

    def __init__(self, model, input_name: str, paths: list[Path]) -> None:
        self.detector = OnnxDetector(model, ModelRegistry())
        self.input_name = input_name
        self.paths = iter(paths)

    def get_next(self):
        for path in self.paths:
            image = cv2.imread(str(path))
            if image is not None:
                return {self.input_name: self.detector.preprocess(_frame(image))}
        return None

    def rewind(self) -> None:  # Not needed by MinMax, kept for the interface.
        pass


def _float_decode_nodes(model_path: Path) -> list[str]:
    """Nodes of the YOLO detection module that are not its conv branches (cv2/cv3)."""
    import onnx
    graph = onnx.load(str(model_path), load_external_data=False).graph
    producer = next(n for n in graph.node if graph.output[0].name in n.output)
    head = producer.name.rsplit("/", 1)[0] + "/"
    return [n.name for n in graph.node
            if n.name.startswith(head) and not n.name[len(head):].startswith(("cv2.", "cv3."))]


def quantize(args: argparse.Namespace) -> None:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    registry, model = _catalog_model(args.model_id)
    source = registry.path(model.model_id)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    prepared = output.with_suffix(".prep.onnx")
    try:
        # Shape inference and graph optimization before quantization, as ONNX Runtime recommends.
        quant_pre_process(str(source), str(prepared), skip_symbolic_shape=False)
        excluded = _float_decode_nodes(prepared)
        import onnxruntime as ort
        input_name = ort.InferenceSession(str(prepared), providers=["CPUExecutionProvider"]).get_inputs()[0].name
        paths = _images(Path(args.images))
        random.Random(args.seed).shuffle(paths)
        paths = paths[:args.count]
        started = time.perf_counter()
        quantize_static(
            str(prepared), str(output), _LetterboxReader(model, input_name, paths),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt16 if args.activations == "int16" else QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=excluded,
            extra_options={
                # 16-bit Q/DQ needs the contrib ops at opset 17; 8-bit stays in the standard domain,
                # where the CPU provider fuses Q/DQ around Conv into integer kernels.
                "UseQDQContribOps": args.activations == "int16",
                "ActivationSymmetric": False,
                "WeightSymmetric": True,
                "CalibMaxIntermediateOutputs": 16,
            },
        )
    finally:
        # The pre-processed copy is temporary, also when quantization fails.
        prepared.unlink(missing_ok=True)
    print(json.dumps({"model": model.model_id, "output": str(output), "calibration_images": len(paths),
                      "float_nodes": len(excluded), "seconds": round(time.perf_counter() - started, 1),
                      "size_mb": round(output.stat().st_size / 2**20, 1),
                      "source_size_mb": round(source.stat().st_size / 2**20, 1)}))


# ------------------------------------------------------------------------- compare

def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def _match(reference, candidate, iou_threshold: float = 0.5):
    """Greedy one-to-one matching by candidate score, same class only."""
    if not reference or not candidate:
        return []
    ref_boxes = np.array([d.bbox for d in reference])
    cand_boxes = np.array([d.bbox for d in candidate])
    ious = _iou(cand_boxes, ref_boxes)
    used, pairs = set(), []
    for c in sorted(range(len(candidate)), key=lambda i: -candidate[i].confidence):
        options = [(ious[c, r], r) for r in range(len(reference))
                   if r not in used and reference[r].class_id == candidate[c].class_id and ious[c, r] >= iou_threshold]
        if options:
            iou, r = max(options)
            used.add(r)
            pairs.append((r, c, float(iou)))
    return pairs


def _latency(detector: OnnxDetector, images: list[np.ndarray], repeats: int) -> float:
    tensors = [detector.preprocess(_frame(image)) for image in images[:repeats]]
    detector.predict(tensors[0])
    started = time.perf_counter()
    for tensor in tensors:
        detector.predict(tensor)
    return (time.perf_counter() - started) / len(tensors) * 1000


def compare(args: argparse.Namespace) -> None:
    registry, model = _catalog_model(args.model_id)
    variants = ModelRegistry(registry.base_dir)
    variants.register(model)
    variants.register(replace(model, model_id=model.model_id + "__quant", weights=str(Path(args.quantized).resolve())))
    reference = OnnxDetector(model, variants, device=args.device)
    candidate = OnnxDetector(variants.get(model.model_id + "__quant"), variants, device=args.device)
    images = [cv2.imread(str(p)) for p in _images(Path(args.images), args.limit)]
    report = {"model": model.model_id, "quantized": args.quantized, "images": len(images), "thresholds": {}}
    for threshold in args.thresholds:
        for detector in (reference, candidate):
            detector.model = replace(detector.model, postprocess={**detector.model.postprocess, "conf": threshold})
        n_ref = n_cand = 0
        ious, score_diffs = [], []
        for image in images:
            frame = _frame(image)
            ref, cand = reference.detect(frame).detections, candidate.detect(frame).detections
            pairs = _match(ref, cand)
            n_ref += len(ref)
            n_cand += len(cand)
            ious += [iou for _, _, iou in pairs]
            score_diffs += [abs(ref[r].confidence - cand[c].confidence) for r, c, _ in pairs]
        matched = len(ious)
        report["thresholds"][str(threshold)] = {
            "float_detections": n_ref, "quant_detections": n_cand,
            "recall_vs_float": round(matched / n_ref, 4) if n_ref else None,
            "precision_vs_float": round(matched / n_cand, 4) if n_cand else None,
            "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
            "mean_abs_score_diff": round(float(np.mean(score_diffs)), 4) if score_diffs else None,
        }
    report["latency_ms"] = {"float": round(_latency(reference, images, args.repeats), 1),
                            "quant": round(_latency(candidate, images, args.repeats), 1)}
    report["provider"] = reference.runtime_choice.provider if reference.runtime_choice else None
    print(json.dumps(report, indent=2))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("calib")
    p.add_argument("--videos", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--per-video", type=int, default=100)
    p.add_argument("--split", type=float, default=0.7, help="fraction of each video used for calibration")
    p.add_argument("--vehicle-model", default=Settings.vehicle_model)
    p.add_argument("--vehicle-classes", default=Settings.vehicle_classes)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=calib)
    p = sub.add_parser("quantize")
    p.add_argument("--model-id", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--activations", choices=("int16", "uint8"), default="int16")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=quantize)
    p = sub.add_parser("compare")
    p.add_argument("--model-id", required=True)
    p.add_argument("--quantized", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 0.25])
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--device", default="cpu")
    p.add_argument("--report")
    p.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
