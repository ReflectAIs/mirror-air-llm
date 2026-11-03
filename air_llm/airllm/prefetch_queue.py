"""Bounded asynchronous prefetch queue for AirLLM layer streaming.

This module separates *loading* from *inference*: a small pool of worker
threads reads layer shards from disk while the inference thread executes
already-resident layers. It provides:

* A bounded queue so we never over-allocate memory with uncontrolled prefetch.
* Cancellation of stale prefetch jobs (e.g. when the window slides past them).
* Graceful shutdown that drains in-flight work and joins worker threads.
* A ``get()`` that blocks until a requested layer is ready, with a timeout.

The queue is backend-agnostic: the ``loader`` callable it is given decides how
a layer is actually read (safetensors on CUDA/CPU, MLX on Apple Silicon).
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Callable, Dict, Optional

logger = logging.getLogger(__name__)


class PrefetchCancelled(Exception):
    """Raised when a prefetch job is cancelled before it completes."""


class PrefetchQueue:
    """A bounded, cancellable prefetch queue for layer loading.

    Parameters
    ----------
    loader : Callable[[int], object]
        A callable that loads and returns the state dict for a layer index.
    max_workers : int
        Number of worker threads (default 1 — a single disk reader is usually
        optimal for SSD-backed models and avoids saturating the disk).
    max_queue_size : int
        Maximum number of pending prefetch jobs. Beyond this, new prefetch
        requests are dropped (never blocking inference).
    """

    def __init__(
        self,
        loader: Callable[[int], object],
        max_workers: int = 1,
        max_queue_size: int = 2,
    ) -> None:
        self._loader = loader
        self._max_workers = max(1, max_workers)
        self._max_queue_size = max(1, max_queue_size)

        self._jobs: Dict[int, "queue.Queue"] = {}
        self._jobs_lock = threading.Lock()
        # Indices that were cancelled; their results are discarded even if a
        # worker had already started loading them.
        self._cancelled: set = set()
        self._work_queue: "queue.Queue[Optional[int]]" = queue.Queue()
        self._shutdown = threading.Event()

        self._threads = [
            threading.Thread(target=self._worker, daemon=True, name=f"prefetch-{i}")
            for i in range(self._max_workers)
        ]
        for t in self._threads:
            t.start()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def submit(self, idx: int) -> bool:
        """Request that layer ``idx`` be loaded asynchronously.

        Returns True if the job was accepted, False if it was dropped (already
        pending, queue full, or shutting down). Never blocks.
        """
        if self._shutdown.is_set():
            return False
        with self._jobs_lock:
            if idx in self._jobs:
                return False  # already pending
            if len(self._jobs) >= self._max_queue_size:
                return False  # bounded queue: drop rather than over-allocate
            self._jobs[idx] = queue.Queue(maxsize=1)
        try:
            self._work_queue.put(idx)
        except Exception:  # noqa: BLE001 - queue closed
            with self._jobs_lock:
                self._jobs.pop(idx, None)
            return False
        return True

    def get(self, idx: int, timeout: Optional[float] = None) -> object:
        """Block until layer ``idx`` is loaded and return its state dict.

        Raises :class:`PrefetchCancelled` if the job was cancelled, or
        ``queue.Empty`` on timeout.
        """
        with self._jobs_lock:
            job = self._jobs.get(idx)
            cancelled = idx in self._cancelled
        if job is None:
            if cancelled:
                raise PrefetchCancelled(f"prefetch of layer {idx} cancelled")
            # Not prefetched; load synchronously.
            return self._loader(idx)
        try:
            result = job.get(timeout=timeout)
        finally:
            with self._jobs_lock:
                self._jobs.pop(idx, None)
                self._cancelled.discard(idx)
        if isinstance(result, Exception):
            raise result
        return result

    def cancel(self, idx: int) -> bool:
        """Cancel a pending prefetch job for layer ``idx``.

        Returns True if a job was cancelled, False if there was nothing to
        cancel. A job already being executed by a worker cannot be interrupted,
        but its result will be discarded.
        """
        with self._jobs_lock:
            job = self._jobs.pop(idx, None)
            self._cancelled.add(idx)
        if job is None:
            return False
        try:
            job.put_nowait(PrefetchCancelled(f"prefetch of layer {idx} cancelled"))
        except queue.Full:
            pass
        return True

    def cancel_all(self) -> None:
        """Cancel all pending prefetch jobs."""
        with self._jobs_lock:
            idxs = list(self._jobs.keys())
        for idx in idxs:
            self.cancel(idx)
        with self._jobs_lock:
            self._cancelled.clear()

    def pending(self) -> int:
        """Number of currently pending (not yet completed) prefetch jobs."""
        with self._jobs_lock:
            return len(self._jobs)

    def shutdown(self, wait: bool = True) -> None:
        """Stop accepting work and (optionally) wait for workers to finish."""
        self._shutdown.set()
        # Wake workers so they observe the shutdown flag.
        for _ in self._threads:
            try:
                self._work_queue.put_nowait(None)
            except queue.Full:
                pass
        if wait:
            for t in self._threads:
                t.join(timeout=5.0)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _worker(self) -> None:
        while not self._shutdown.is_set():
            try:
                idx = self._work_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if idx is None:
                continue
            with self._jobs_lock:
                job = self._jobs.get(idx)
                cancelled = idx in self._cancelled
            if job is None:
                continue  # cancelled while queued
            try:
                result = self._loader(idx)
            except Exception as exc:  # noqa: BLE001 - surface to caller
                result = exc
            if cancelled:
                # The job was cancelled while we were loading; discard the
                # result so a later get() raises PrefetchCancelled.
                continue
            try:
                job.put(result)
            except queue.Full:
                pass  # caller already timed out / cancelled; discard result