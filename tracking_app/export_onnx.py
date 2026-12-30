"""Regenerate app ONNX checkpoints from the YOLO training weights listed under "export" in models.json."""
from pathlib import Path

from tracking_app.common.files import read_json
from tracking_app.config import CATALOG, ROOT


def main() -> None:
    from ultralytics import YOLO

    options = read_json(CATALOG)["export"]
    for name in options["sources"]:
        source = ROOT / name
        if not source.is_file():
            raise FileNotFoundError(source)
        output = Path(YOLO(str(source)).export(format="onnx", imgsz=options["imgsz"], dynamic=False, simplify=True,
                                               opset=options["opset"]))
        print(f"{source.name} -> {output}")


if __name__ == "__main__":
    main()
