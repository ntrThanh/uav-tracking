"""Run the original COCO-pretrained detectors on the clips CCTV dataset.

The outputs have the same five-class cache format as ``clips_bench.py`` so its
``track`` and ``eval`` commands can be reused. COCO class IDs differ between the
two libraries: Ultralytics uses contiguous 0-79 IDs, while RF-DETR returns the
sparse COCO category IDs (1-90). Neither mapping is the VisDrone mapping.

Example::

    python -m src.evaluation.clips_coco_baselines --det yolo11m_coco \
        --data /path/to/clips-tests-annotations --out results/clips_coco
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from src.evaluation.clips_bench import ROOT, load_sequences, log, write_atomic

YOLO_COCO_TO_CLIPS = {1: 0, 2: 1, 3: 2, 5: 3, 7: 4}
RFDETR_COCO_TO_CLIPS = {2: 0, 3: 1, 4: 2, 6: 3, 8: 4}
WEIGHTS = {
    "yolo11m_coco": ROOT / "weights/pretrained/yolo11m.pt",
    "rfdetr_m_coco": ROOT / "weights/pretrained/rf-detr-medium.pth",
    "frcnn_r50_coco": ROOT / "weights/pretrained/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_predictor(det: str, device: str, conf: float):
    weights = WEIGHTS[det]
    if not weights.is_file():
        raise FileNotFoundError(weights)

    if det == "yolo11m_coco":
        from ultralytics import YOLO

        model = YOLO(str(weights))
        expected = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
        if any(str(model.names[k]).lower() != name for k, name in expected.items()):
            raise ValueError(f"Unexpected YOLO COCO class names: {model.names}")

        def predict(image: np.ndarray) -> np.ndarray:
            boxes = model.predict(image, imgsz=640, conf=conf, iou=0.7, max_det=1000,
                                  device=device, verbose=False)[0].boxes
            return np.c_[boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(),
                         boxes.cls.cpu().numpy()].reshape(-1, 6)

        mapping = YOLO_COCO_TO_CLIPS
        settings = {"imgsz": 640, "nms_iou": 0.7, "max_det": 1000}
    elif det == "rfdetr_m_coco":
        from PIL import Image
        from rfdetr import RFDETRMedium
        from rfdetr.assets.coco_classes import COCO_CLASSES

        mapping = RFDETR_COCO_TO_CLIPS
        expected = {2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}
        if any(COCO_CLASSES.get(k) != name for k, name in expected.items()):
            raise ValueError("Unexpected RF-DETR COCO category IDs")
        model = RFDETRMedium(pretrain_weights=str(weights), num_classes=90,
                              resolution=576, device=device)

        def predict(image: np.ndarray) -> np.ndarray:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            det = model.predict(Image.fromarray(rgb), threshold=conf)
            return np.c_[det.xyxy, det.confidence, det.class_id].reshape(-1, 6)

        settings = {"resolution": 576, "nms": None, "max_det": 300}
    else:
        import torch
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights,
            fasterrcnn_resnet50_fpn_v2,
        )

        mapping = RFDETR_COCO_TO_CLIPS  # torchvision also uses sparse COCO IDs.
        names = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"]
        expected = {2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}
        if any(names[k] != name for k, name in expected.items()):
            raise ValueError("Unexpected torchvision COCO category IDs")
        model = fasterrcnn_resnet50_fpn_v2(
            weights=None, weights_backbone=None, min_size=800, max_size=1333,
            box_detections_per_img=1000,
        )
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        model = model.to(device).eval()

        def predict(image: np.ndarray) -> np.ndarray:
            rgb = np.ascontiguousarray(image[:, :, ::-1])
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255).to(device)
            with torch.inference_mode():
                result = model([tensor])[0]
            return np.c_[result["boxes"].cpu().numpy(),
                         result["scores"].cpu().numpy(),
                         result["labels"].cpu().numpy()].reshape(-1, 6)

        settings = {"min_size": 800, "max_size": 1333, "nms_iou": 0.5, "max_det": 1000}

    def predict_mapped(image: np.ndarray) -> np.ndarray:
        raw = predict(image)
        if len(raw) == 0:
            return raw
        ids = raw[:, 5].astype(int)
        keep = np.isin(ids, list(mapping))
        out = raw[keep].copy()
        out[:, 5] = [mapping[k] for k in ids[keep]]
        return out

    return predict_mapped, {"weights": str(weights.relative_to(ROOT)),
                            "weights_sha256": sha256(weights), "conf": conf,
                            "class_mapping": {str(k): v for k, v in mapping.items()},
                            **settings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--det", choices=sorted(WEIGHTS), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results/clips_coco")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--seqs", nargs="+")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    import torch

    seqs = load_sequences(args.data, args.seqs)
    predict, settings = make_predictor(args.det, args.device, args.conf)
    out_dir = args.out / "dets" / args.det
    out_dir.mkdir(parents=True, exist_ok=True)
    warm = [p for s in seqs for p in s.images][: args.warmup]
    for path in warm:
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        predict(image)
    log(f"{args.det}: {len(seqs)} sequences, {sum(s.length for s in seqs)} frames")

    cuda = args.device.startswith("cuda")
    start = time.perf_counter()
    per_seq, all_ms, decode_s = {}, [], 0.0
    for seq in seqs:
        cache = out_dir / f"{seq.name}.txt"
        if cache.is_file() and not args.force:
            log(f"{seq.name}: cached, skipped", 1)
            continue
        lines, ms = [], []
        for frame, path in enumerate(seq.images, 1):
            t0 = time.perf_counter()
            image = cv2.imread(str(path))
            decode_s += time.perf_counter() - t0
            if image is None:
                raise FileNotFoundError(path)
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            dets = predict(image)
            if cuda:
                torch.cuda.synchronize()
            ms.append(1000 * (time.perf_counter() - t0))
            for x1, y1, x2, y2, score, cls in dets:
                lines.append(f"{frame},-1,{x1:.2f},{y1:.2f},{x2-x1:.2f},{y2-y1:.2f},{score:.5f},{int(cls)}\n")
        write_atomic(cache, lines)
        all_ms.extend(ms)
        per_seq[seq.name] = {"frames": seq.length, "boxes": len(lines),
                             "ms_per_frame": float(np.mean(ms))}
        log(f"{seq.name}: {seq.length} frames, {len(lines)} boxes, {np.mean(ms):.1f} ms/frame", 1)

    elapsed = time.perf_counter() - start
    values = np.asarray(all_ms, dtype=float)
    if not len(values):
        raise RuntimeError("No uncached frames processed; timing metadata would be invalid")
    meta = {"det": args.det, **settings, "batch": 1, "warmup_frames": len(warm),
            "frames": len(values), "ms_per_frame": float(values.mean()),
            "ms_per_frame_median": float(np.median(values)),
            "ms_per_frame_p95": float(np.percentile(values, 95)),
            "fps_model": float(1000 / values.mean()), "decode_seconds": decode_s,
            "wall_seconds": elapsed, "fps_wall": len(values) / elapsed,
            "gpu": torch.cuda.get_device_name(torch.device(args.device)) if cuda else "cpu",
            "torch": torch.__version__, "sequences": per_seq}
    (out_dir / "timing.json").write_text(json.dumps(meta, indent=2))
    log(f"Done {args.det}: {meta['ms_per_frame']:.1f} ms/frame model "
        f"({meta['fps_model']:.1f} FPS), wall {elapsed/60:.1f} min")


if __name__ == "__main__":
    main()
