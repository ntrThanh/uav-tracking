"""ONNX Runtime provider selection for the desktop app."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


class UnsupportedBackendError(RuntimeError):
    pass


@dataclass(frozen=True)
class RuntimeChoice:
    runtime: str
    device: str
    provider: str | None
    attempts: tuple[str, ...]
    fallback_used: bool


def device_candidates(device: str, fallback: tuple[str, ...] = ("cpu",)) -> tuple[str, ...]:
    if device == "auto":
        ordered = ("cuda", *fallback)
    else:
        ordered = (device, *fallback)
    return tuple(dict.fromkeys(ordered))


@lru_cache(maxsize=1)
def physical_cores() -> int:
    """Physical core count. ONNX Runtime defaults to logical CPUs, and SMT siblings slow convolutions."""
    try:
        import psutil
        count = psutil.cpu_count(logical=False)
        if count:
            return count
    except ImportError:
        pass
    cores = set()
    for topology in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology"):
        try:
            package = (topology / "physical_package_id").read_text().strip()
            cores.add((package, (topology / "core_id").read_text().strip()))
        except OSError:
            continue
    return len(cores) or max(1, (os.cpu_count() or 2) // 2)


def session_options() -> Any:
    """Shared CPU threading policy; TRACKING_ORT_THREADS overrides the physical core count."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    try:
        threads = int(os.environ.get("TRACKING_ORT_THREADS", "0") or 0)
    except ValueError:  # A malformed override falls back to the physical core count.
        threads = 0
    options.intra_op_num_threads = threads if threads > 0 else physical_cores()
    options.inter_op_num_threads = 1
    return options


def providers_for(device: str) -> list[str]:
    """Provider list for sessions that accept a CPU fallback (OCR)."""
    import onnxruntime as ort
    available = ort.get_available_providers()
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device == "cuda" and "CUDAExecutionProvider" not in available:
        raise RuntimeError("ONNX Runtime has no CUDAExecutionProvider")
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]


def open_onnx(path: str, device: str, fallback: tuple[str, ...] = ("cpu",)) -> tuple[Any, RuntimeChoice]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise UnsupportedBackendError("ONNX Runtime is not installed") from exc
    available = set(ort.get_available_providers())
    attempted = []
    errors = []
    for candidate in device_candidates(device, fallback):
        provider = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}.get(candidate.split(":")[0])
        attempted.append(candidate)
        if provider not in available:
            errors.append(f"{candidate}: provider unavailable")
            continue
        try:
            options = [{"device_id": int(candidate.split(":", 1)[1])}] if candidate.startswith("cuda:") else [{}]
            session = ort.InferenceSession(path, session_options(), providers=[(provider, options[0])])
            if session.get_providers()[0] != provider:
                raise RuntimeError(f"provider changed to {session.get_providers()}")
            return session, RuntimeChoice("onnxruntime", candidate, provider, tuple(attempted), len(attempted) > 1)
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")
    raise UnsupportedBackendError("ONNX model could not load: " + "; ".join(errors))
