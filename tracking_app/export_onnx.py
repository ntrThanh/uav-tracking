"""Export the three COCO CCTV detectors and the pretrained MSMT17 encoder for the desktop."""
import argparse
import hashlib
from pathlib import Path
from shutil import copyfile, copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import onnx
import torch
from torch import nn

from .config import CATALOG, ROOT
from .engine.models import ModelRegistry

PRETRAINED = ROOT / "weights/pretrained"
COCO = {
    "coco_yolo11m_onnx": (
        "yolo11m.pt", "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt",
        "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95"),
    "coco_fasterrcnn_r50_v2_onnx": (
        "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth",
        "https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth",
        "dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf"),
    "coco_rfdetr_medium_onnx": (
        "rf-detr-medium.pth", "https://storage.googleapis.com/rfdetr/medium_coco/checkpoint_best_regular.pth",
        "749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8"),
}
ONNX = {
    "osnet": ("osnet_x0_25_msmt17.onnx",
              "https://huggingface.co/anriha/osnet_x0_25_msmt17/resolve/"
              "1e22b925c70caa5591e9fab3f5540af8484bcad8/osnet_x0_25_msmt17.onnx",
              "e78604f4ccda49b8f41cd0f8f7303800ce75d2361895ebb0729513c1bf53d277"),
    "morsetechlab_plate_yolo11s_onnx": (
        "morsetechlab_yolo11s.onnx", "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/"
        "251a30d7daedca065f56e04b0af04052c907c68f/license-plate-finetune-v1s.onnx",
        "301e4239442b3a533c868ad1cc2ec38933e75ca53e5c94c58755cff2cfb294b7"),
}
OPTIONAL = {
    "coco_yolo11n_onnx": ROOT / "tracking_app/models/vehicle/yolo11n.pt",
    "visdrone_yolo11m_onnx": ROOT / "weights/turning/T1_yolo11m_640_det/best_yolo11m.pt",
    "traffic_plate_yolo11s_onnx": ROOT / "tracking_app/models/plate/plate_yolo11s.pt",
}


def pretrained(filename: str, url: str, checksum: str) -> Path:
    """Verify the exact baseline before loading any PyTorch checkpoint."""
    target = PRETRAINED / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        source = target
        if not source.exists():
            source = Path(tmp) / filename
            print(f"Downloading {filename}", flush=True)
            with urlopen(url, timeout=120) as response, source.open("wb") as stream:
                copyfileobj(response, stream)
        with source.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                raise ValueError(f"Unexpected SHA-256 for {filename}. Check the pretrained weights.")
        if source != target:
            source.rename(target)
    return target


class YoloVehicles(nn.Module):
    """Keep the winning COCO class before filtering, so people cannot become vehicles."""
    def __init__(self, path: Path):
        super().__init__()
        from ultralytics import YOLO
        self.model = YOLO(str(path)).model.eval().fuse()
        self.model.model[-1].export = True
        self.model.model[-1].format = "onnx"
        self.register_buffer("ids", torch.tensor([1, 2, 3, 5, 7]).view(1, 5, 1))

    def forward(self, image):
        output = self.model(image)
        score, label = output[:, 4:].max(dim=1, keepdim=True)
        return torch.cat((output[:, :4], score * (label == self.ids)), dim=1)


def vehicle_rows(boxes, scores, labels):
    # Torchvision and RF-DETR use sparse COCO IDs. Return the five contiguous CCTV IDs.
    ids = torch.tensor([2, 3, 4, 6, 8], device=labels.device)
    row, category = torch.where(labels[:, None] == ids)
    return torch.cat((boxes[row], scores[row, None], category.float()[:, None]), dim=1)


class FasterVehicles(nn.Module):
    def __init__(self, path: Path):
        super().__init__()
        from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
        self.model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None,
                                                box_detections_per_img=1000)
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    def forward(self, image):
        result = self.model([image[0]])[0]
        return vehicle_rows(result["boxes"], result["scores"], result["labels"])


class RFDetrVehicles(nn.Module):
    def __init__(self, path: Path):
        super().__init__()
        from rfdetr import RFDETRMedium
        detector = RFDETRMedium(pretrain_weights=str(path), num_classes=90, resolution=576, device="cpu")
        self.model = detector.model.model.eval()
        self.model.export()
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, image):
        boxes, logits = self.model((image - self.mean) / self.std)
        scores, indices = logits.sigmoid().flatten().topk(300)
        labels = indices % logits.shape[-1]
        xywh = boxes[0, indices // logits.shape[-1]] * 576
        center, half = xywh[:, :2], xywh[:, 2:] / 2
        return vehicle_rows(torch.cat((center - half, center + half), dim=1), scores, labels)


def export_detector(model_id: str, registry: ModelRegistry) -> None:
    meta = registry.get(model_id)
    target = registry.base_dir / meta.weights
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / target.name
        if model_id in OPTIONAL:
            from ultralytics import YOLO
            source = OPTIONAL[model_id]
            if not source.is_file():
                raise FileNotFoundError(source)
            copyfile(source, output.with_suffix(".pt"))
            YOLO(str(output.with_suffix(".pt"))).export(format="onnx", imgsz=640, simplify=False, opset=17)
        else:
            source = pretrained(*COCO[model_id])
            cls = {"ultralytics_yolo": YoloVehicles, "fasterrcnn_resnet50_fpn_v2": FasterVehicles,
                   "rfdetr_medium": RFDetrVehicles}[meta.architecture]
            model = cls(source).eval()
            native = meta.preprocess.get("resize") == "native"
            size = (432, 768) if native else meta.input_size
            axes = {"image": {2: "height", 3: "width"}} if native else {}
            if meta.postprocess["format"] == "decoded_nx6":
                axes["detections"] = {0: "count"}
            with torch.no_grad():
                torch.onnx.export(model, torch.zeros(1, 3, *size), str(output), opset_version=17,
                                  input_names=["image"], output_names=["detections"],
                                  dynamic_axes=axes, dynamo=False)
        onnx.checker.check_model(str(output))
        output.replace(target)
    print(f"{source.name} -> {target}", flush=True)


def install_onnx(name: str, registry: ModelRegistry) -> None:
    source = pretrained(*ONNX[name])
    target = registry.base_dir / ("models/reid/" + source.name if name == "osnet" else registry.get(name).weights)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / target.name
        if name == "osnet":
            model = onnx.load(source)
            # The graph derives its reshape from the input. Only the metadata fixes batch=16.
            for tensor in (model.graph.input[0], model.graph.output[0]):
                tensor.type.tensor_type.shape.dim[0].dim_param = "batch"
            onnx.save(model, output)
        else:
            copyfile(source, output)
        onnx.checker.check_model(str(output))
        output.replace(target)
    print(target, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*COCO, *ONNX, *OPTIONAL])
    args = parser.parse_args()
    registry = ModelRegistry.from_json(CATALOG)
    for name in ([args.model] if args.model else [*COCO, *ONNX]):
        if name in ONNX:
            install_onnx(name, registry)
        else:
            export_detector(name, registry)


if __name__ == "__main__":
    main()
