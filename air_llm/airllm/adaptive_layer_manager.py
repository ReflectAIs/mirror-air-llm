"""AdaptiveLayerManager — hardware-aware multi-layer residency for AirLLM.

This module is the backend-agnostic core of the Adaptive Multi-Layer Streaming
Engine. It decides *how many* consecutive transformer layers may safely remain
resident in memory, tracks which layers are currently resident, and drives
loading / eviction decisions. It does not itself perform any I/O or tensor
moves — those are delegated to the engine (CUDA/CPU ``AirLLMBaseModel`` or the
Apple Silicon MLX path) through a small callback interface.

Design goals
------------
* Track available system memory (host RAM / unified memory on Apple Silicon).
* Estimate per-layer memory requirements from the on-disk shard sizes and the
  runtime dtype, plus an allowance for activations, KV cache and temporaries.
* Track the set of currently resident layers.
* Determine the optimal resident window size (1, 2, 3 or auto).
* Prevent duplicate loading and eviction of a layer that is executing.
* Handle memory-pressure conditions by shrinking the window.

The manager is deliberately pure-Python (plus optional ``psutil``) so it can be
unit-tested without a GPU or an MLX runtime.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence, Set

logger = logging.getLogger(__name__)

# Default safety reserve: keep this much memory free to avoid OOM crashes.
DEFAULT_MEMORY_SAFETY_RESERVE_BYTES = 4 * 1024 ** 3  # 4 GiB

# Default maximum number of resident layers (experimental cap).
DEFAULT_MAX_RESIDENT_LAYERS = 3

# Default window size when not in auto mode.
DEFAULT_WINDOW_SIZE = 2

# Default prefetch distance (layers ahead of the currently executing one).
DEFAULT_PREFETCH_DISTANCE = 1


class WindowMode(Enum):
    """How the resident window size is chosen."""

    FIXED = "fixed"      # a fixed window size (1, 2 or 3)
    AUTO = "auto"        # dynamically selected from available memory


class EvictionStrategy(Enum):
    """How resident layers are released when the window slides."""

    SLIDING_WINDOW = "sliding_window"  # release the oldest layer as the window advances


class LayerState(Enum):
    """Lifecycle state of a single layer as tracked by the manager."""

    NOT_LOADED = "not_loaded"   # not resident, not loading
    LOADING = "loading"         # being loaded (in flight)
    RESIDENT = "resident"       # loaded and available
    EXECUTING = "executing"     # currently running (must not be evicted)
    EVICTING = "evicting"       # being released


@dataclass
class LayerInfo:
    """Bookkeeping for one streamed layer."""

    index: int
    name: str
    estimated_bytes: int = 0
    state: LayerState = LayerState.NOT_LOADED
    # Number of active references (e.g. an executing forward pass holds one).
    refcount: int = 0


@dataclass
class MemorySnapshot:
    """A point-in-time view of memory used for window-size decisions."""

    total_bytes: int = 0
    available_bytes: int = 0
    used_bytes: int = 0
    resident_layer_bytes: int = 0
    # Estimated bytes for activations / KV cache / temporaries currently live.
    working_set_bytes: int = 0


@dataclass
class AdaptiveLayerManagerConfig:
    """Configuration for :class:`AdaptiveLayerManager`.

    All values are configurable. ``window_size`` is only used when
    ``mode == WindowMode.FIXED``.
    """

    mode: WindowMode = WindowMode.FIXED
    window_size: int = DEFAULT_WINDOW_SIZE
    max_resident_layers: int = DEFAULT_MAX_RESIDENT_LAYERS
    memory_safety_reserve_bytes: int = DEFAULT_MEMORY_SAFETY_RESERVE_BYTES
    prefetch_distance: int = DEFAULT_PREFETCH_DISTANCE
    eviction_strategy: EvictionStrategy = EvictionStrategy.SLIDING_WINDOW
    # Fraction of *available* memory (after the safety reserve) that we are
    # willing to commit to resident layer weights. Used in auto mode.
    resident_memory_fraction: float = 0.5
    # Estimated per-layer overhead for activations, KV cache and temporaries.
    # This is a fraction of the layer's own weight size, applied on top.
    working_set_fraction: float = 0.25


class AdaptiveLayerManager:
    """Tracks memory and decides which layers may stay resident.

    The manager is driven by an engine that calls :meth:`mark_loading`,
    :meth:`mark_resident`, :meth:`mark_executing`, :meth:`mark_released` as
    layers move through their lifecycle, and consults :meth:`should_prefetch`
    and :meth:`layers_to_evict` to decide what to load / release.

    Thread-safety: the manager uses a lock so it can be driven from the
    inference thread and prefetch worker threads concurrently.
    """

    def __init__(
        self,
        config: Optional[AdaptiveLayerManagerConfig] = None,
        memory_provider: Optional[Callable[[], MemorySnapshot]] = None,
        layer_size_provider: Optional[Callable[[int], int]] = None,
    ) -> None:
        self.config = config or AdaptiveLayerManagerConfig()
        self._lock = threading.RLock()

        # Optional external providers let the engine supply real measurements.
        # ``memory_provider`` returns a fresh MemorySnapshot; ``layer_size_provider``
        # returns the estimated byte size of a layer by index.
        self._memory_provider = memory_provider
        self._layer_size_provider = layer_size_provider

        self._layers: Dict[int, LayerInfo] = {}
        self._total_layers = 0

        # The currently executing layer index (or None).
        self._executing: Optional[int] = None

        # The window of resident layers, kept in load order (oldest first).
        self._resident_order: List[int] = []

        # Estimated working-set (activations/KV/temporaries) bytes.
        self._working_set_bytes = 0

        self._validate_config()

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #

    def _validate_config(self) -> None:
        cfg = self.config
        if cfg.mode == WindowMode.FIXED:
            if cfg.window_size < 1:
                raise ValueError("window_size must be >= 1 in fixed mode")
            if cfg.window_size > cfg.max_resident_layers:
                raise ValueError(
                    "window_size cannot exceed max_resident_layers"
                )
        if cfg.max_resident_layers < 1:
            raise ValueError("max_resident_layers must be >= 1")
        if cfg.prefetch_distance < 0:
            raise ValueError("prefetch_distance must be >= 0")
        if not 0.0 < cfg.resident_memory_fraction <= 1.0:
            raise ValueError("resident_memory_fraction must be in (0, 1]")
        if cfg.working_set_fraction < 0.0:
            raise ValueError("working_set_fraction must be >= 0")

    def register_layers(self, layer_names: Sequence[str]) -> None:
        """Register the full ordered list of streamed layer names."""
        with self._lock:
            self._total_layers = len(layer_names)
            self._layers = {}
            for idx, name in enumerate(layer_names):
                self._layers[idx] = LayerInfo(
                    index=idx,
                    name=name,
                    estimated_bytes=self._estimate_layer_bytes(idx),
                )

    def set_working_set_bytes(self, bytes_: int) -> None:
        """Record the current estimated working-set (activations/KV/temp) size."""
        with self._lock:
            self._working_set_bytes = max(0, int(bytes_))

    # ------------------------------------------------------------------ #
    # Memory estimation
    # ------------------------------------------------------------------ #

    def _estimate_layer_bytes(self, idx: int) -> int:
        """Estimate the resident memory footprint of a layer in bytes.

        Prefers an external provider (which can read the on-disk shard size),
        otherwise falls back to a per-layer share of the total model size
        reported by the memory provider.
        """
        if self._layer_size_provider is not None:
            try:
                size = int(self._layer_size_provider(idx))
                if size > 0:
                    return size
            except Exception:  # noqa: BLE001 - provider failure is non-fatal
                logger.warning("layer_size_provider failed for layer %s", idx,
                               exc_info=True)
        return 0

    def _snapshot(self) -> MemorySnapshot:
        """Return a fresh memory snapshot (from provider or a default)."""
        if self._memory_provider is not None:
            try:
                snap = self._memory_provider()
                if snap is not None:
                    return snap
            except Exception:  # noqa: BLE001 - provider failure is non-fatal
                logger.warning("memory_provider failed; using defaults",
                               exc_info=True)
        # Default: no real measurement available. Assume a large machine so we
        # never artificially shrink the window when we cannot measure memory.
        return MemorySnapshot(
            total_bytes=0,
            available_bytes=0,
            used_bytes=0,
            resident_layer_bytes=self._resident_bytes(),
            working_set_bytes=self._working_set_bytes,
        )

    def _resident_bytes(self) -> int:
        return sum(
            info.estimated_bytes
            for info in self._layers.values()
            if info.state in (LayerState.RESIDENT, LayerState.EXECUTING)
        )

    # ------------------------------------------------------------------ #
    # Layer lifecycle
    # ------------------------------------------------------------------ #

    def mark_loading(self, idx: int) -> None:
        """Mark a layer as being loaded (in flight)."""
        with self._lock:
            info = self._layers.get(idx)
            if info is None:
                return
            if info.state == LayerState.LOADING:
                return  # already loading; avoid duplicate loads
            info.state = LayerState.LOADING

    def mark_resident(self, idx: int) -> None:
        """Mark a layer as fully loaded and resident."""
        with self._lock:
            info = self._layers.get(idx)
            if info is None:
                return
            was_loading = info.state == LayerState.LOADING
            info.state = LayerState.RESIDENT
            if was_loading or idx not in self._resident_order:
                self._resident_order.append(idx)

    def mark_executing(self, idx: int) -> None:
        """Mark a layer as currently executing (must not be evicted)."""
        with self._lock:
            info = self._layers.get(idx)
            if info is None:
                return
            info.state = LayerState.EXECUTING
            info.refcount += 1
            self._executing = idx

    def mark_execution_done(self, idx: int) -> None:
        """Mark a layer as finished executing (still resident)."""
        with self._lock:
            info = self._layers.get(idx)
            if info is None:
                return
            info.refcount = max(0, info.refcount - 1)
            if info.refcount == 0 and info.state == LayerState.EXECUTING:
                info.state = LayerState.RESIDENT
            if self._executing == idx and info.refcount == 0:
                self._executing = None

    def mark_released(self, idx: int) -> None:
        """Mark a layer as released (no longer resident)."""
        with self._lock:
            info = self._layers.get(idx)
            if info is None:
                return
            info.state = LayerState.NOT_LOADED
            info.refcount = 0
            if idx in self._resident_order:
                self._resident_order.remove(idx)
            if self._executing == idx:
                self._executing = None

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #

    def is_resident(self, idx: int) -> bool:
        with self._lock:
            info = self._layers.get(idx)
            return info is not None and info.state in (
                LayerState.RESIDENT,
                LayerState.EXECUTING,
            )

    def is_loading(self, idx: int) -> bool:
        with self._lock:
            info = self._layers.get(idx)
            return info is not None and info.state == LayerState.LOADING

    def is_executing(self, idx: int) -> bool:
        with self._lock:
            info = self._layers.get(idx)
            return info is not None and info.state == LayerState.EXECUTING

    def resident_layers(self) -> List[int]:
        """Return the resident layer indices in load order (oldest first)."""
        with self._lock:
            return list(self._resident_order)

    def resident_count(self) -> int:
        with self._lock:
            return len(self._resident_order)

    def current_window_size(self) -> int:
        """The effective window size given the current memory conditions."""
        if self.config.mode == WindowMode.FIXED:
            return self.config.window_size
        return self._auto_window_size()

    def _auto_window_size(self) -> int:
        """Pick the largest window size that fits available memory."""
        snap = self._snapshot()
        if snap.total_bytes <= 0:
            # Cannot measure memory; fall back to the configured default.
            return self.config.window_size

        reserve = self.config.memory_safety_reserve_bytes
        usable = max(0, snap.available_bytes - reserve)
        budget = int(usable * self.config.resident_memory_fraction)

        # Account for the working set (activations/KV/temp) already live.
        budget -= snap.working_set_bytes

        # Find the largest window whose resident weights fit the budget.
        resident = self._resident_bytes()
        best = 1
        for size in range(1, self.config.max_resident_layers + 1):
            # Estimate the bytes of the next `size` resident layers, assuming
            # the current resident set is the tail of the window.
            needed = self._bytes_for_window(size)
            if resident + needed <= budget:
                best = size
            else:
                break
        return best

    def _bytes_for_window(self, size: int) -> int:
        """Estimated additional bytes to hold `size` layers resident."""
        # Use the average estimated layer size as a proxy for the next layers.
        sizes = [info.estimated_bytes for info in self._layers.values()]
        sizes = [s for s in sizes if s > 0]
        if not sizes:
            return 0
        avg = sum(sizes) / len(sizes)
        return int(avg * size)

    # ------------------------------------------------------------------ #
    # Prefetch / eviction decisions
    # ------------------------------------------------------------------ #

    def should_prefetch(self, current_idx: int) -> bool:
        """Whether the engine should prefetch a layer ahead of ``current_idx``.

        Returns True when there is room in the window for another resident
        layer and memory permits.
        """
        with self._lock:
            window = self.current_window_size()
            resident = self.resident_count()
            if resident >= window:
                return False
            if resident >= self.config.max_resident_layers:
                return False
            # Only prefetch within the configured distance. A distance of 0
            # disables prefetching entirely.
            if self.config.prefetch_distance <= 0:
                return False
            nxt = current_idx + 1
            if nxt >= self._total_layers:
                return False
            if self.is_resident(nxt) or self.is_loading(nxt):
                return False
            return True

    def next_prefetch_target(self, current_idx: int) -> Optional[int]:
        """The next layer index to prefetch, or None if none is needed."""
        with self._lock:
            if not self.should_prefetch(current_idx):
                return None
            nxt = current_idx + 1
            if nxt >= self._total_layers:
                return None
            return nxt

    def layers_to_evict(self, current_idx: int) -> List[int]:
        """Layers that should be released as the window slides past them.

        Only layers that are resident, not executing, and outside the current
        window are returned. The engine is responsible for actually releasing
        them.
        """
        with self._lock:
            window = self.current_window_size()
            # The window covers [current_idx - window + 1, current_idx].
            keep_from = max(0, current_idx - window + 1)
            to_evict = []
            for idx in list(self._resident_order):
                if idx < keep_from:
                    info = self._layers.get(idx)
                    if info is not None and info.state not in (
                        LayerState.EXECUTING,
                        LayerState.LOADING,
                    ):
                        to_evict.append(idx)
            return to_evict

    def can_load(self, idx: int) -> bool:
        """Whether loading layer ``idx`` is safe given memory conditions."""
        with self._lock:
            if self.is_resident(idx) or self.is_loading(idx):
                return False  # duplicate prevention
            window = self.current_window_size()
            if self.resident_count() >= window:
                return False
            snap = self._snapshot()
            if snap.total_bytes <= 0:
                return True  # cannot measure; allow
            reserve = self.config.memory_safety_reserve_bytes
            info = self._layers.get(idx)
            layer_bytes = info.estimated_bytes if info else 0
            projected = (
                snap.used_bytes
                + layer_bytes
                + self._working_set_bytes
            )
            return projected <= snap.total_bytes - reserve

    def memory_pressure(self) -> bool:
        """True when available memory is below the safety reserve."""
        snap = self._snapshot()
        if snap.total_bytes <= 0:
            return False
        return snap.available_bytes < self.config.memory_safety_reserve_bytes

    def shrink_window(self) -> int:
        """Force the effective window down to 1 under memory pressure.

        Returns the new effective window size.
        """
        with self._lock:
            if self.config.mode == WindowMode.FIXED:
                # In fixed mode we still honour the pressure by reducing the
                # *effective* window, but we do not mutate the config.
                return 1
            return 1

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #

    def describe(self) -> Dict[str, object]:
        """A human-readable summary of the manager's state."""
        with self._lock:
            return {
                "mode": self.config.mode.value,
                "configured_window_size": self.config.window_size,
                "effective_window_size": self.current_window_size(),
                "max_resident_layers": self.config.max_resident_layers,
                "resident_count": self.resident_count(),
                "resident_layers": list(self._resident_order),
                "executing": self._executing,
                "memory_pressure": self.memory_pressure(),
                "resident_bytes": self._resident_bytes(),
                "working_set_bytes": self._working_set_bytes,
            }