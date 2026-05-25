"""VRAM lifecycle helpers for whisper backend instances."""

from __future__ import annotations

import gc
import weakref
from typing import Any, Protocol

_ACTIVE_BACKENDS: list[weakref.ReferenceType[Any]] = []


class ReleasableBackend(Protocol):
    def release_vram(self) -> list[str]: ...


def register_backend(backend: Any) -> None:
    """Track a backend instance for cleanup-time VRAM release."""

    _ACTIVE_BACKENDS.append(weakref.ref(backend))


def release_whisper_vram() -> list[str]:
    """Release VRAM held by registered whisper backends and clear the registry."""

    actions: list[str] = []
    for backend_ref in _ACTIVE_BACKENDS:
        backend = backend_ref()
        if backend is None:
            continue
        release = getattr(backend, "release_vram", None)
        if callable(release):
            actions.extend(release())

    _ACTIVE_BACKENDS.clear()
    actions.extend(_release_torch_cuda_cache())
    gc.collect()
    return actions


def _release_torch_cuda_cache() -> list[str]:
    try:
        import torch
    except ImportError:
        return []

    if not torch.cuda.is_available():
        return []

    torch.cuda.empty_cache()
    if hasattr(torch.cuda, "ipc_collect"):
        torch.cuda.ipc_collect()
    return ["torch.cuda.empty_cache"]
