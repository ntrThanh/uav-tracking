# PyInstaller recipe for Linux and Windows. Build with installer/build.py.
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent
APP = ROOT / "tracking_app"
MODELS = [
    "vehicle/yolo11n.onnx", "vehicle/best_yolo11m.onnx", "plate/plate_yolo11s.onnx",
    "reid/osnet_x0_25_msmt17.onnx",
    "ocr/PP-OCRv5_mobile_det/inference.onnx", "ocr/PP-OCRv5_mobile_det/inference.yml",
    "ocr/latin_PP-OCRv5_mobile_rec/inference.onnx", "ocr/latin_PP-OCRv5_mobile_rec/inference.yml",
]
missing = [name for name in MODELS if not (APP / "models" / name).is_file()]
if missing:
    raise SystemExit(f"Missing models, see tracking_app/README.md: {missing}")

datas = [(str(APP / "models" / name), str(Path("tracking_app/models") / Path(name).parent)) for name in MODELS]
datas += [(str(APP / "models.json"), "tracking_app"),
          (str(APP / "engine/trackers/configs/*.yaml"), "tracking_app/engine/trackers/configs")]

# Trackers and plugins are discovered by name at run time. The *_lib variants need boxmot and PyTorch.
hidden = [name for package in ("tracking_app.engine.trackers.algorithms", "tracking_app.plugins")
          for name in collect_submodules(package) if ".lib_" not in name]

native = [path for path in APP.glob("traffic_core.*") if path.suffix in (".so", ".pyd")]
if not native:
    raise SystemExit("The Rust module is missing. Run: python -m tracking_app.build_native")

a = Analysis([str(ROOT / "installer/launcher.py")], pathex=[str(ROOT)], datas=datas,
             binaries=[(str(path), "tracking_app") for path in native], hiddenimports=hidden,
             excludes=["torch", "torchvision", "boxmot", "ultralytics", "paddle", "paddleocr", "matplotlib",
                       "pandas", "IPython", "pytest"])
exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name="GiamSatGiaoThong", console=False, upx=False)
COLLECT(exe, a.binaries, a.datas, name="GiamSatGiaoThong", upx=False)
