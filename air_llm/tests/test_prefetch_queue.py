"""Unit tests for the bounded asynchronous PrefetchQueue (Phase 4)."""

import importlib.util
import sys
import time
import unittest
from pathlib import Path

_AIRLLM_DIR = Path(__file__).parents[1] / "airllm"


def _load_module(name, filename):
    path = _AIRLLM_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_pq = _load_module("airllm.prefetch_queue", "prefetch_queue.py")

PrefetchCancelled = _pq.PrefetchCancelled
PrefetchQueue = _pq.PrefetchQueue


class TestPrefetchQueue(unittest.TestCase):
    def test_submit_and_get(self):
        q = PrefetchQueue(loader=lambda idx: f"layer-{idx}", max_workers=1)
        try:
            self.assertTrue(q.submit(0))
            self.assertEqual(q.get(0, timeout=2.0), "layer-0")
        finally:
            q.shutdown()

    def test_duplicate_submit_rejected(self):
        q = PrefetchQueue(loader=lambda idx: f"layer-{idx}", max_workers=1)
        try:
            self.assertTrue(q.submit(0))
            self.assertFalse(q.submit(0))  # already pending
        finally:
            q.shutdown()

    def test_bounded_queue_drops_when_full(self):
        # max_queue_size=1 -> only one pending job allowed.
        q = PrefetchQueue(loader=lambda idx: time.sleep(0.2) or idx, max_workers=1, max_queue_size=1)
        try:
            self.assertTrue(q.submit(0))
            self.assertFalse(q.submit(1))  # queue full -> dropped
        finally:
            q.shutdown()

    def test_get_synchronous_when_not_prefetched(self):
        q = PrefetchQueue(loader=lambda idx: f"sync-{idx}", max_workers=1)
        try:
            # No submit -> get loads synchronously.
            self.assertEqual(q.get(5, timeout=2.0), "sync-5")
        finally:
            q.shutdown()

    def test_cancel_pending_job(self):
        q = PrefetchQueue(loader=lambda idx: time.sleep(0.5) or idx, max_workers=1)
        try:
            self.assertTrue(q.submit(0))
            self.assertTrue(q.cancel(0))
            # get() on a cancelled job raises PrefetchCancelled.
            with self.assertRaises(PrefetchCancelled):
                q.get(0, timeout=2.0)
        finally:
            q.shutdown()

    def test_cancel_nonexistent_returns_false(self):
        q = PrefetchQueue(loader=lambda idx: idx, max_workers=1)
        try:
            self.assertFalse(q.cancel(99))
        finally:
            q.shutdown()

    def test_cancel_all(self):
        q = PrefetchQueue(loader=lambda idx: time.sleep(0.5) or idx, max_workers=1, max_queue_size=3)
        try:
            q.submit(0)
            q.submit(1)
            q.cancel_all()
            self.assertEqual(q.pending(), 0)
        finally:
            q.shutdown()

    def test_loader_exception_surfaces(self):
        def bad_loader(idx):
            raise RuntimeError(f"boom-{idx}")

        q = PrefetchQueue(loader=bad_loader, max_workers=1)
        try:
            q.submit(0)
            with self.assertRaises(RuntimeError):
                q.get(0, timeout=2.0)
        finally:
            q.shutdown()

    def test_shutdown_stops_accepting(self):
        q = PrefetchQueue(loader=lambda idx: idx, max_workers=1)
        q.shutdown()
        self.assertFalse(q.submit(0))


if __name__ == "__main__":
    unittest.main()