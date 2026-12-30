"""Reading and replacing small files safely."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_bytes(path: Path, data: bytes) -> Path:
    """Write next to the target first, so a crash never leaves half a file under the real name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return path


def write_json(path: Path, data: Any) -> Path:
    return write_bytes(path, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))
