"""Build the double-click package for the current system: python installer/build.py [--output DIR]

Needs installer/requirements.txt in a clean environment and the ONNX models. PyInstaller cannot cross-build, so the
Windows package must be built on Windows (see .github/workflows/package.yml).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "GiamSatGiaoThong"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE.parent / "dist")
    output = parser.parse_args().output.resolve()
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", str(output),
                    "--workpath", str(output / "work"), str(HERE / "app.spec")], check=True)
    shutil.copy2(HERE / "HUONG_DAN.txt", output / NAME)
    windows = sys.platform == "win32"
    # tar keeps the executable permission that Linux needs for double-click.
    archive = shutil.make_archive(str(output / f"{NAME}-{'Windows' if windows else 'Linux'}"),
                                  "zip" if windows else "gztar", output, NAME)
    print(f"{archive} ({Path(archive).stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
