"""Check the selected session, or all COCO CCTV models with --cctv."""
from __future__ import annotations

import argparse
import importlib.util
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Settings


def check(settings: Settings | None = None, *, cctv: bool = False) -> list[str]:
    problems = []
    for name in ("tkinter", "PIL", "cv2", "numpy", "scipy", "yaml", "onnxruntime"):
        if importlib.util.find_spec(name) is None:
            problems.append(f"Missing Python module: {name}")
    if problems:
        return problems

    from .config import CATALOG, CCTV_MODELS, CCTV_TRACKERS, Settings, load_settings
    from .engine.models import ModelRegistry
    from .engine.trackers import load_config
    from .engine.trackers.registry import get_algorithm

    if settings is None:
        settings = Settings.from_dict({}) if cctv else load_settings()
    registry = ModelRegistry.from_json(CATALOG)
    models = []
    if cctv:
        models.extend(CCTV_MODELS)
    elif settings.vehicle_backend == "engine":
        models.append(settings.vehicle_model)
    if settings.plate_interval and settings.plate_backend == "engine":
        models.append(settings.plate_model)
    for model_id in models:
        try:
            registry.path(model_id)
        except FileNotFoundError as exc:
            hint = " Set the plate interval to 0 to track vehicles only." if model_id == settings.plate_model else ""
            problems.append(f"Missing model: {exc.filename or str(exc)}.{hint}")
    if settings.tracker_backend == "engine":
        for name in (CCTV_TRACKERS if cctv else (settings.tracker,)):
            config = load_config(name)
            if get_algorithm(name).needs_encoder(config):
                path = registry.base_dir / config.reid_weights
                if not path.is_file():
                    problems.append(f"Missing {name} ReID weights: {path}")
    return problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cctv", action="store_true", help="check all three COCO detectors and both trackers")
    try:
        issues = check(cctv=parser.parse_args().cctv)
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from error
    if issues:
        for issue in issues:
            print(issue)
        raise SystemExit(1)
    print("Tracking app: dependencies and ONNX files are ready.")
