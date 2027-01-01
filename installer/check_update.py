"""Let a built package replace an older copy of itself: python installer/check_update.py dist/GiamSatGiaoThong

Runs the same steps as the update button after the download, with the real programs of this system.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TIMEOUT_S = 120
GUIDE, USER_FILE = "HUONG_DAN.txt", "của tôi.txt"


def wait_until(condition, what: str) -> None:
    deadline = time.monotonic() + TIMEOUT_S
    while not condition():
        if time.monotonic() > deadline:
            raise SystemExit(f"FAIL {what}")
        time.sleep(0.5)
    print(f"OK   {what}", flush=True)


def close_program(executable: Path) -> None:
    """Close only the program in the temporary folder of this test."""
    if sys.platform == "win32":
        script = f"Get-Process | Where-Object {{ $_.Path -eq '{executable}' }} | Stop-Process -Force"
        subprocess.run(["powershell", "-NoProfile", "-Command", script], check=False)
    else:
        subprocess.run(["pkill", "-f", str(executable)], check=False)


def main(package: Path) -> None:
    folder = Path(tempfile.mkdtemp(prefix="update ")).resolve()
    program = folder / package.name
    shutil.copytree(package, program, symlinks=True)
    unpacked = program / ".update/new" / package.name
    shutil.copytree(package, unpacked, symlinks=True)
    guide = (program / GUIDE).read_bytes()
    (program / GUIDE).write_text("old version", encoding="utf-8")
    (program / USER_FILE).write_text("keep", encoding="utf-8")
    name = package.name + (".exe" if sys.platform == "win32" else "")
    # Stands for the old program, which closes a moment after it has started the update.
    old = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3)"])
    finisher = subprocess.Popen([str(unpacked / name), "--finish-update", str(program), str(old.pid)], cwd=program)
    time.sleep(1)
    assert (program / GUIDE).read_bytes() != guide, "files were replaced before the old program had closed"
    old.wait()
    try:
        assert finisher.wait(TIMEOUT_S) == 0, "the finishing step failed"
        wait_until(lambda: (program / GUIDE).read_bytes() == guide, "the files were replaced")
        # Only the installed new program deletes this folder, so it has started and knows about the update.
        wait_until(lambda: not (program / ".update").exists(), "the new version started and cleaned up")
        assert (program / USER_FILE).read_text(encoding="utf-8") == "keep", "a file of the user was lost"
        print("OK   files of the user were kept")
    finally:
        close_program(program / name)
        time.sleep(2)
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
