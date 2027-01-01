"""Wait for another process that is not a child of this one."""
from __future__ import annotations

import os
import sys
import time

_POLL_S = 0.1


def wait_for_exit(process: int, timeout_s: float) -> bool:
    """False if the process is still there after the timeout."""
    return _wait_windows(process, timeout_s) if sys.platform == "win32" else _wait_posix(process, timeout_s)


def _wait_posix(process: int, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            os.kill(process, 0)
        except ProcessLookupError:
            return True
        except PermissionError:  # The number now belongs to somebody else's process.
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(_POLL_S)


def _wait_windows(process: int, timeout_s: float) -> bool:
    import ctypes
    from ctypes import wintypes

    synchronize, finished = 0x00100000, 0
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(synchronize, False, process)
    if not handle:
        return True
    try:
        return kernel.WaitForSingleObject(handle, int(timeout_s * 1000)) == finished
    finally:
        kernel.CloseHandle(handle)
