"""Multi-layer sliding-window streaming engine for AirLLM.

This module implements the Phase 3 sliding-window pipeline on top of the
:class:`AdaptiveLayerManager` and :class:`PrefetchQueue`. It is backend-agnostic:
the engine that uses it supplies callbacks for loading a layer, moving it to the
accelerator, executing it, and releasing it.

The engine guarantees:

* Correct layer ordering (layers execute strictly sequentially).
* No duplicate loading (the manager tracks residency).
* No eviction of an executing layer (the manager refuses it).
* Overlap of disk I/O with computation via the prefetch queue.
* Graceful handling of loading failures and cancellation.
* A single-layer fallback mode identical to the original AirLLM behaviour.

The engine does *not* run dependent transformer layers concurrently — the
objective is concurrent I/O and compute, not violating sequential transformer
execution.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .adaptive_layer_manager import (
    AdaptiveLayerManager,
    AdaptiveLayerManagerConfig,
    WindowMode,
)
from .prefetch_queue import PrefetchCancelled, PrefetchQueue

logger = logging.getLogger(__name__)


@dataclass
class LayerExecutionResult:
    """Result of executing one layer through the streaming engine."""

    index: int
    output: object
    loaded_from_disk: bool = False  # True if this layer was not already resident


class MultiLayerStreamEngine:
    """Drives the sliding-window residency of transformer layers.

    Parameters
    ----------
    layer_names : list[str]
        Ordered names of the streamed layers.
    load_layer : Callable[[int], object]
        Load a layer's state dict from disk by index.
    move_to_device : Callable[[int, object], None]
        Move a loaded layer's weights onto the accelerator.
    execute : Callable[[int], object]
        Run the layer's forward pass (the layer is already on-device).
    release : Callable[[int], None]
        Release a layer's weights back to meta / free them.
    manager : AdaptiveLayerManager, optional
        A pre-configured manager; created from ``config`` if omitted.
    prefetch_queue : PrefetchQueue, optional
        A pre-configured queue; created from ``load_layer`` if omitted.
    """

    def __init__(
        self,
        layer_names: List[str],
        load_layer: Callable[[int], object],
        move_to_device: Callable[[int, object], None],
        execute: Callable[[int], object],
        release: Callable[[int], None],
        manager: Optional[AdaptiveLayerManager] = None,
        prefetch_queue: Optional[PrefetchQueue] = None,
    ) -> None:
        self.layer_names = list(layer_names)
        self._load_layer = load_layer
        self._move_to_device = move_to_device
        self._execute = execute
        self._release = release

        self.manager = manager or AdaptiveLayerManager()
        self.manager.register_layers(self.layer_names)

        self._prefetch = prefetch_queue or PrefetchQueue(
            loader=self._load_layer, max_workers=1, max_queue_size=2
        )
        self._prefetch_loader = self._load_layer
        # Whether the background prefetch worker is used. When False, layers
        # are loaded synchronously in the main thread. This is required for
        # backends where loading creates lazy arrays tied to the calling
        # thread (e.g. MLX), because a background thread's arrays cannot be
        # evaluated in the main thread.
        self.prefetch_enabled = True

        self._lock = threading.RLock()
        # Cache of loaded state dicts for resident layers, keyed by index.
        self._resident_state: Dict[int, object] = {}
        # Stats for benchmarking / diagnostics.
        self.stats = {
            "disk_loads": 0,
            "cache_hits": 0,
            "evictions": 0,
            "prefetch_submits": 0,
            "prefetch_cancels": 0,
        }

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def run(self, start_idx: int = 0, end_idx: Optional[int] = None) -> object:
        """Execute layers ``[start_idx, end_idx)`` in order, streaming weights.

        Returns the output of the last executed layer. ``end_idx`` defaults to
        the number of layers.
        """
        if end_idx is None:
            end_idx = len(self.layer_names)
        last_output = None
        for idx in range(start_idx, end_idx):
            last_output = self.execute_layer(idx)
        return last_output

    def execute_layer(self, idx: int) -> object:
        """Execute a single layer, loading / evicting as needed.

        This is the core of the sliding-window pipeline. It:
        1. Ensures the layer is resident (loading it if not).
        2. Marks it executing (so it cannot be evicted).
        3. Runs the forward pass.
        4. Marks execution done.
        5. Evicts layers that have slid out of the window.
        6. Prefetches the next layer if memory permits.
        """
        with self._lock:
            # 1. Ensure resident.
            if not self.manager.is_resident(idx):
                self._ensure_loaded(idx)

            # 2. Mark executing.
            self.manager.mark_executing(idx)

            # 3. Run the forward pass.
            try:
                output = self._execute(idx)
            finally:
                self.manager.mark_execution_done(idx)

            # 4. Evict layers that slid out of the window.
            self._evict_out_of_window(idx)

            # 5. Prefetch the next layer if memory permits.
            self._maybe_prefetch(idx)

            return output

    def shutdown(self) -> None:
        """Cancel pending prefetch and stop worker threads."""
        self._prefetch.cancel_all()
        self._prefetch.shutdown(wait=True)

    def get_resident_state(self, idx: int) -> object:
        """Return the already-loaded state dict for a resident layer.

        This lets the execute callback reuse the weights that were loaded by
        the prefetch queue, avoiding a redundant second disk load.
        """
        with self._lock:
            return self._resident_state.get(idx)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _ensure_loaded(self, idx: int) -> None:
        """Load layer ``idx`` (from prefetch cache or disk) and move to device."""
        if self.manager.is_resident(idx):
            return
        if self.prefetch_enabled and self.manager.is_loading(idx):
            # Another thread is loading it; wait for it via the queue.
            state = self._prefetch.get(idx)
        else:
            self.manager.mark_loading(idx)
            if self.prefetch_enabled:
                try:
                    state = self._prefetch.get(idx)
                except PrefetchCancelled:
                    # The prefetch was cancelled; load synchronously.
                    state = self._load_layer(idx)
            else:
                # Prefetch disabled: load synchronously in the main thread.
                # This is required for backends (e.g. MLX) where loading creates
                # lazy arrays tied to the calling thread.
                state = self._load_layer(idx)
            self.stats["disk_loads"] += 1

        self._move_to_device(idx, state)
        self._resident_state[idx] = state
        self.manager.mark_resident(idx)

    def _evict_out_of_window(self, current_idx: int) -> None:
        """Release layers that have slid out of the resident window."""
        for idx in self.manager.layers_to_evict(current_idx):
            if idx in self._resident_state:
                try:
                    self._release(idx)
                except Exception:  # noqa: BLE001 - log and continue
                    logger.warning("failed to release layer %s", idx, exc_info=True)
                self._resident_state.pop(idx, None)
                self.manager.mark_released(idx)
                self.stats["evictions"] += 1

    def _maybe_prefetch(self, current_idx: int) -> None:
        """Prefetch the next layer if the manager says there is room."""
        if not self.prefetch_enabled:
            return
        target = self.manager.next_prefetch_target(current_idx)
        if target is None:
            return
        if self.manager.can_load(target):
            self.manager.mark_loading(target)
            if self._prefetch.submit(target):
                self.stats["prefetch_submits"] += 1
            else:
                # Queue full or duplicate; undo the loading mark.
                self.manager.mark_released(target)