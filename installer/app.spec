# PyInstaller recipe for Linux and Windows. Build with installer/build.py.
import json
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent
APP = ROOT / "tracking_app"
CATALOG = json.loads((APP / "models.json").read_text(encoding="utf-8"))
OCR = [(Path(item["folder"]), item["backend"]) for item in CATALOG["ocr"]]
OCR.append((Path("models/ocr") / json.loads((APP / "config/defaults/settings.json").read_text())["ocr_detection_dir"],
            OCR[0][1]))
MODELS = [Path(model["weights"]) for model in CATALOG["models"]] + [Path("models/reid/osnet_x0_25_msmt17.onnx")]
MODELS += [folder / name for folder, backend in OCR for name in CATALOG["ocr_backends"][backend]]
MODELS += [folder / "LICENSE" for folder, _backend in OCR if (APP / folder / "LICENSE").is_file()]
missing = [name for name in MODELS if not (APP / name).is_file()]
if missing:
    raise SystemExit(f"Missing models, see tracking_app/README.md: {[str(name) for name in missing]}")

datas = [(str(APP / name), str(Path("tracking_app") / name.parent)) for name in MODELS]
# Defaults, translations, plate rules, tracker settings and the database schema are read as files at run time.
datas += [(str(path), str(Path("tracking_app") / path.relative_to(APP).parent)) for path in sorted(APP.rglob("*"))
          if path.suffix in (".json", ".yaml", ".sql") and not {"models", "native"} & set(path.relative_to(APP).parts[:-1])]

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
