"""Memory and layer-size providers for the AdaptiveLayerManager.

These providers give the manager real measurements instead of relying on free
system memory alone:

* :func:`host_memory_provider` — total / available / used host memory. On Apple
  Silicon this is the *unified* memory pool shared by CPU and GPU, so it is the
  right thing to track for MPS workloads.
* :func:`shard_size_provider` — the on-disk size of a layer's shard, used as a
  lower bound for its resident footprint.

The providers are deliberately dependency-light: ``psutil`` is used when
available, with a pure-``os`` fallback so the manager can still be unit-tested
in a bare environment.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable, Optional

from .adaptive_layer_manager import MemorySnapshot

logger = logging.getLogger(__name__)

try:
    import psutil

    _HAS_PSUTIL = True
except ImportError:  # pragma: no cover - psutil is optional
    psutil = None  # type: ignore[assignment]
    _HAS_PSUTIL = False


def host_memory_provider() -> MemorySnapshot:
    """Return a :class:`MemorySnapshot` of the host (unified) memory pool.

    On Apple Silicon this reflects the unified memory shared by the CPU and the
    MPS accelerator, which is exactly the pool that matters for layer residency.
    """
    if _HAS_PSUTIL:
        vm = psutil.virtual_memory()
        return MemorySnapshot(
            total_bytes=vm.total,
            available_bytes=vm.available,
            used_bytes=vm.used,
            resident_layer_bytes=0,
            working_set_bytes=0,
        )

    # Fallback: parse /proc/meminfo on Linux; on macOS use sysctl. This is a
    # best-effort path for environments without psutil.
    total = _total_memory_bytes()
    available = _available_memory_bytes()
    return MemorySnapshot(
        total_bytes=total,
        available_bytes=available,
        used_bytes=max(0, total - available),
        resident_layer_bytes=0,
        working_set_bytes=0,
    )


def _total_memory_bytes() -> int:
    try:
        if os.name == "posix" and os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return kb * 1024
        if os.uname().sysname == "Darwin":  # pragma: no cover - macOS
            out = os.popen("sysctl -n hw.memsize").read().strip()
            if out.isdigit():
                return int(out)
    except Exception:  # noqa: BLE001 - best effort
        logger.warning("could not read total memory", exc_info=True)
    return 0


def _available_memory_bytes() -> int:
    try:
        if os.name == "posix" and os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        kb = int(line.split()[1])
                        return kb * 1024
    except Exception:  # noqa: BLE001 - best effort
        logger.warning("could not read available memory", exc_info=True)
    return 0


def shard_size_provider(checkpoint_path: str) -> Callable[[int], int]:
    """Return a layer-size provider that reads on-disk shard sizes.

    The returned callable takes a layer index and returns the byte size of that
    layer's shard file (0 if unknown). This is a lower bound on the layer's
    resident footprint; the manager adds a working-set allowance on top.
    """

    def _size(idx: int) -> int:
        # The engine passes layer *names* to the manager; here we only have the
        # index, so we need the name. We resolve it lazily by scanning the
        # checkpoint directory for the shard files and matching by index.
        #
        # To keep this simple and robust, we cache a mapping of index -> path
        # built from the checkpoint directory on first call.
        if not hasattr(_size, "_cache"):
            _size._cache = _build_index_cache(checkpoint_path)  # type: ignore[attr-defined]
        path = _size._cache.get(idx)  # type: ignore[attr-defined]
        if path is None:
            return 0
        try:
            return os.path.getsize(path)
        except OSError:
            return 0

    return _size


def _build_index_cache(checkpoint_path: str) -> dict:
    """Map layer index -> shard file path by scanning the checkpoint dir.

    Shard files are named ``<layer_name>.safetensors`` (or ``.mlx.npz`` on the
    MLX path). We extract the trailing integer from names that look like
    ``...layers.<N>`` to map them to indices.
    """
    cache: dict = {}
    root = Path(checkpoint_path)
    if not root.exists():
        return cache
    for path in root.iterdir():
        name = path.name
        if not (name.endswith(".safetensors") or name.endswith(".mlx.npz")):
            continue
        # Strip all known extensions: ".safetensors", ".mlx.npz", ".mlx".
        stem = name
        for ext in (".safetensors", ".mlx.npz", ".mlx"):
            if stem.endswith(ext):
                stem = stem[: -len(ext)]
                break
        # Match the trailing layer index in e.g. "model.layers.12".
        marker = ".layers."
        if marker in stem:
            tail = stem.rsplit(marker, 1)[1]
            if tail.isdigit():
                cache[int(tail)] = str(path)
    return cache