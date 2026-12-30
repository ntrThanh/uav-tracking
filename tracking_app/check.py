"""Validate the local desktop runtime and all bundled ONNX files."""
from __future__ import annotations

import importlib.util
from pathlib import Path

REQUIRED_PACKAGES = ("tkinter", "PIL", "cv2", "numpy", "scipy", "yaml", "onnxruntime")


def check() -> list[str]:
    missing = [f"Missing Python module: {name}" for name in REQUIRED_PACKAGES if importlib.util.find_spec(name) is None]
    if missing:
        return missing  # The app's own modules cannot be imported without them.
    from tracking_app.catalog import ocr_files, registry
    from tracking_app.common.native import native_error
    from tracking_app.config import Settings

    problems, settings, models = [native_error()] if native_error() else [], Settings(), registry()
    for model_id in (settings.vehicle_model, settings.plate_model):
        try:
            models.path(model_id)
        except FileNotFoundError as exc:
            problems.append(f"Missing model: {exc.filename or str(exc)}")
    problems += [f"Missing OCR model: {Path(folder) / name}"
                 for folder in (settings.ocr_detection_dir, settings.ocr_model_dir)
                 for name in ocr_files(settings.ocr_backend) if not (Path(folder) / name).is_file()]
    return problems


def main() -> int:
    issues = check()
    print("\n".join(issues) if issues else "Tracking app: dependencies and ONNX files are ready.")
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
