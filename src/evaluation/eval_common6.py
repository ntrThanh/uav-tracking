"""COCO weights against VisDrone fine-tuned weights on DET test-dev, over the six classes both label sets share.

Same protocol as src/notebooks/08-compare-3det-pretrain-finetune-map-kaggle.ipynb: score >= 0.001, pycocotools with
maxDets 1000; ignored regions, tricycle and awning-tricycle are crowd boxes of every class. Not the official
ten-class VisDrone mAP.

Usage (from the project root):
    python -m src.evaluation.eval_common6 --det rfdetr_m --stage finetuned --out results/tables/common6
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COMMON = {1: "person", 2: "bicycle", 3: "car", 4: "truck", 5: "bus", 6: "motorcycle"}
FROM_VISDRONE = {1: 1, 2: 1, 3: 2, 4: 3, 5: 3, 6: 4, 9: 5, 10: 6}
FROM_NAME = {name: key for key, name in COMMON.items()}
CONF, MAX_DET = 0.001, 1000
FINETUNED = {"frcnn_r50": "weights/turning/T2_frcnn_r50_v2_det_seed0/best_frcnn.pt",
             "rfdetr_m": "runs/det/T3det_rfdetr_m_576_det/checkpoint_best_total.pth"}


def ground_truth(path: Path) -> dict:
    source, annotations = json.loads(path.read_text()), []

    def add(image: int, category: int, box: list[float], crowd: bool) -> None:
        if box[2] > 0 and box[3] > 0:
            annotations.append({"id": len(annotations) + 1, "image_id": image, "category_id": category,
                                "bbox": [float(v) for v in box], "area": float(box[2] * box[3]),
                                "iscrowd": int(crowd)})

    for item in source["annotations"]:
        common = FROM_VISDRONE.get(item["category_id"])
        for category in ([common] if common else COMMON):
            add(item["image_id"], category, item["bbox"], common is None)
    for region in source["ignored_regions"]:
        for category in COMMON:
            add(region["image_id"], category, region["bbox"], True)
    return {"info": {}, "licenses": [], "images": source["images"], "annotations": annotations,
            "categories": [{"id": key, "name": name} for key, name in COMMON.items()]}


def frcnn(weights: Path | None, device: str):
    import torch
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
    from torchvision.transforms.functional import to_tensor

    options = {"min_size": 800, "max_size": 1333, "box_score_thresh": CONF, "box_nms_thresh": 0.5,
               "box_detections_per_img": MAX_DET}
    if weights is None:
        pretrained = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        model = fasterrcnn_resnet50_fpn_v2(weights=pretrained, **options)
        classes = {index: FROM_NAME.get(name) for index, name in enumerate(pretrained.meta["categories"])}
    else:
        payload = torch.load(weights, map_location="cpu", weights_only=False)
        model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=11, **options)
        model.load_state_dict(payload.get("model", payload), strict=True)
        classes = FROM_VISDRONE
    model.to(device).eval()

    def predict(image):
        with torch.inference_mode():
            out = model([to_tensor(image).to(device)])[0]
        return out["boxes"].cpu().numpy(), out["labels"].cpu().numpy(), out["scores"].cpu().numpy()
    return predict, classes


def rfdetr(weights: Path | None, device: str):
    from rfdetr import RFDETRMedium
    from rfdetr.assets.coco_classes import COCO_CLASSES

    if weights is None:
        model = RFDETRMedium(device=device)
        classes = {int(key): FROM_NAME.get(name) for key, name in COCO_CLASSES.items()}
    else:
        model = RFDETRMedium(pretrain_weights=str(weights), num_classes=10, resolution=576, device=device)
        classes = {key - 1: common for key, common in FROM_VISDRONE.items()}

    def predict(image):
        found = model.predict(image, threshold=CONF)
        return found.xyxy, found.class_id, found.confidence
    return predict, classes


def evaluate(truth: dict, predictions: list[dict]) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO()
    gt.dataset = truth
    gt.createIndex()
    result = COCOeval(gt, gt.loadRes(predictions), "bbox")
    result.params.maxDets = [1, 100, MAX_DET]
    result.evaluate()
    result.accumulate()
    precision = result.eval["precision"]  # IoU, recall, class, area, maxDets

    def mean(values: np.ndarray) -> float:
        return round(100 * float(values[values >= 0].mean()), 2)

    return {"mAP50_95": mean(precision[:, :, :, 0, -1]), "mAP50": mean(precision[0, :, :, 0, -1]),
            **{f"AP_{size}": mean(precision[:, :, :, index, -1])
               for index, size in enumerate(("small", "medium", "large"), 1)},
            "per_class": {name: mean(precision[:, :, index, 0, -1]) for index, name in enumerate(COMMON.values())}}


def main() -> None:
    from PIL import Image

    parser = argparse.ArgumentParser()
    parser.add_argument("--det", choices=FINETUNED, required=True)
    parser.add_argument("--stage", choices=("pretrained", "finetuned"), required=True)
    parser.add_argument("--weights", help="another fine-tuned checkpoint")
    parser.add_argument("--name", help="output name; default <det>_<stage>")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=ROOT / "results/tables/common6")
    args = parser.parse_args()
    weights = ROOT / (args.weights or FINETUNED[args.det]) if args.stage == "finetuned" else None
    truth = ground_truth(ROOT / "data/processed/coco_det/test-dev.json")
    predict, classes = {"frcnn_r50": frcnn, "rfdetr_m": rfdetr}[args.det](weights, args.device)
    predictions = []
    for image in truth["images"]:
        with Image.open(ROOT / "data/raw" / image["file_name"]) as picture:
            boxes, labels, scores = predict(picture.convert("RGB"))
        for (x1, y1, x2, y2), label, score in zip(boxes, labels, scores):
            common = classes.get(int(label))
            if common and x2 > x1 and y2 > y1:
                predictions.append({"image_id": image["id"], "category_id": common, "score": float(score),
                                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]})
    row = {"det": args.det, "stage": args.stage, "n_images": len(truth["images"]), "n_dets": len(predictions),
           "weights": str(weights.relative_to(ROOT)) if weights else "COCO",
           "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest() if weights else None,
           **evaluate(truth, predictions)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name or f'{args.det}_{args.stage}'}.json").write_text(json.dumps(row, indent=2))
    print(json.dumps(row))


if __name__ == "__main__":
    main()
