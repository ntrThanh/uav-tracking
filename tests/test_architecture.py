"""The app is a modular monolith: modules depend on each other in one direction and only through their public face."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "tracking_app"
# A module may import the ones above it, never the ones below it.
LAYERS = (("common", "engine"), ("config", "i18n"), ("catalog", "updates"),
          ("counting", "ocr", "plate", "rendering", "speed", "tracking", "vehicle"),
          ("pipeline", "storage"), ("sessions", "reporting"), ("plugins",), ("bootstrap",), ("remote",), ("ui",),
          ("__main__", "build_native", "check", "export_onnx", "quantize_onnx"))
LEVEL = {module: level for level, modules in enumerate(LAYERS) for module in modules}
# The engine is a library of its own and `common` has no public face; both are imported file by file.
OPEN = {"common": None, "engine": None, "config": {"paths", "tuning"}}


def _files():
    return [path for path in sorted(APP.rglob("*.py"))
            if not {"native", "models"} & set(path.relative_to(APP).parts[:-1])]


def _module(path: Path) -> str:
    part = path.relative_to(APP).parts[0]
    return part.removesuffix(".py")


def _imports(path: Path):
    """(module, file inside it or None, imported names) for every import of the app, also inside functions."""
    package = ("tracking_app", *path.relative_to(APP).parts[:-1])
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            targets = [(alias.name.split("."), []) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = list(package[:len(package) - node.level + 1]) if node.level else []
            targets = [(base + (node.module.split(".") if node.module else []), [alias.name for alias in node.names])]
        else:
            continue
        for parts, names in targets:
            if parts[:1] != ["tracking_app"]:
                continue
            if len(parts) == 1:
                yield from ((name, None, []) for name in names if name in LEVEL)
            else:
                yield parts[1], parts[2] if len(parts) > 2 else None, names


def test_every_module_has_a_layer():
    assert {_module(path) for path in _files()} - {"__init__"} == set(LEVEL)


@pytest.mark.parametrize("path", _files(), ids=lambda path: str(path.relative_to(APP)))
def test_module_boundaries(path):
    module = _module(path)
    if module == "__init__":
        return
    for target, inner, names in _imports(path):
        if target == module:
            continue
        assert LEVEL[target] < LEVEL[module], f"{module} must not depend on {target}"
        allowed = OPEN.get(target, set())
        assert inner is None or allowed is None or inner in allowed, f"import {target}, not {target}.{inner}"
        assert not [name for name in names if name.startswith("_") and name != "_"], f"private name of {target}"


def test_features_do_not_know_each_other_or_the_interface():
    for path in _files():
        if LEVEL.get(_module(path), 0) == LEVEL["ocr"]:
            targets = {target for target, _inner, _names in _imports(path)} - {_module(path)}
            assert targets <= {"common", "engine", "config", "catalog"}, path


def test_only_the_interface_uses_tkinter():
    for path in _files():
        names = {alias.name for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                 if isinstance(node, (ast.Import, ast.ImportFrom))
                 for alias in ([ast.alias(node.module or "")] if isinstance(node, ast.ImportFrom) else node.names)}
        if any(name.split(".")[0] in ("tkinter", "PIL") for name in names):
            assert _module(path) in ("ui", "__main__"), path


def test_model_names_and_addresses_are_not_written_in_code():
    """They belong to models.json and config/defaults."""
    from tracking_app.common.files import read_json
    catalog, tuning = read_json(APP / "models.json"), read_json(APP / "config/defaults/tuning.json")
    values = {model["model_id"] for model in catalog["models"]} | {item["folder"] for item in catalog["ocr"]}
    values |= {Path(item["folder"]).name for item in catalog["ocr"]} | {tuning["remote"]["host"]}
    for path in _files():
        used = {node.value for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        assert not used & values, path
