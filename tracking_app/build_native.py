"""Build the Rust part of the app and put it next to the Python code: python -m tracking_app.build_native

Needs Rust (https://rustup.rs) and a C++ compiler. NASM is optional and makes MP4 encoding faster.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CRATE = HERE / "native"


def build() -> Path:
    if not shutil.which("cargo"):
        raise SystemExit("Rust is not installed. Get it from https://rustup.rs, then run this again.")
    environment = {**os.environ, "PYO3_PYTHON": sys.executable}
    subprocess.run(["cargo", "build", "--release", "--locked"], cwd=CRATE, env=environment, check=True)
    folder = Path(os.environ.get("CARGO_TARGET_DIR") or "target")
    built, name = {"win32": ("traffic_core.dll", "traffic_core.pyd"),
                   "darwin": ("libtraffic_core.dylib", "traffic_core.abi3.so")}.get(
        sys.platform, ("libtraffic_core.so", "traffic_core.abi3.so"))
    target = HERE / name
    # Replace, not overwrite: a running app may have the old file mapped.
    temporary = target.with_suffix(".tmp")
    shutil.copy2(CRATE / folder / "release" / built, temporary)
    temporary.replace(target)
    return target


if __name__ == "__main__":
    print(f"Built {build()}")
