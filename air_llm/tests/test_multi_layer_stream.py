"""Unit tests for the MultiLayerStreamEngine (Phase 3 & 7).

These tests use a fake in-memory "disk" and a fake execution callback, so they
verify the sliding-window residency, ordering, duplicate-prevention, eviction
logic and generation correctness without any real model or accelerator.

The modules are loaded directly from their file paths (rather than through the
``airllm`` package ``__init__``) so the tests run in a minimal environment
without MLX / transformers / sentencepiece installed.
"""

import importlib.util
import sys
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


# Load dependencies first so the relative imports in multi_layer_stream resolve.
_alm = _load_module("airllm.adaptive_layer_manager", "adaptive_layer_manager.py")
_pq = _load_module("airllm.prefetch_queue", "prefetch_queue.py")
_mls = _load_module("airllm.multi_layer_stream", "multi_layer_stream.py")

AdaptiveLayerManager = _alm.AdaptiveLayerManager
AdaptiveLayerManagerConfig = _alm.AdaptiveLayerManagerConfig
WindowMode = _alm.WindowMode
MultiLayerStreamEngine = _mls.MultiLayerStreamEngine


class FakeDisk:
    """Simulates on-disk layer shards with a load counter."""

    def __init__(self, n_layers):
        self.n_layers = n_layers
        self.load_counts = [0] * n_layers

    def load(self, idx):
        self.load_counts[idx] += 1
        return {"layer": idx, "weights": f"w{idx}"}


class TestMultiLayerStream(unittest.TestCase):
    def _make_engine(self, window_size, n_layers=4, auto=False):
        disk = FakeDisk(n_layers)
        layer_names = [f"layer.{i}" for i in range(n_layers)]
        resident = {}
        executed = []
        released = []

        def load_layer(idx):
            return disk.load(idx)

        def move_to_device(idx, state):
            resident[idx] = state

        def execute(idx):
            executed.append(idx)
            return idx

        def release(idx):
            released.append(idx)
            resident.pop(idx, None)

        mode = WindowMode.AUTO if auto else WindowMode.FIXED
        manager = AdaptiveLayerManager(
            AdaptiveLayerManagerConfig(mode=mode, window_size=window_size)
        )
        engine = MultiLayerStreamEngine(
            layer_names=layer_names,
            load_layer=load_layer,
            move_to_device=move_to_device,
            execute=execute,
            release=release,
            manager=manager,
        )
        return engine, disk, executed, released, resident

    def test_single_layer_window_executes_in_order(self):
        engine, disk, executed, released, _ = self._make_engine(window_size=1, n_layers=4)
        try:
            engine.run()
            self.assertEqual(executed, [0, 1, 2, 3])
            # Every layer loaded exactly once.
            self.assertEqual(disk.load_counts, [1, 1, 1, 1])
        finally:
            engine.shutdown()

    def test_two_layer_window_avoids_duplicate_loads(self):
        engine, disk, executed, released, _ = self._make_engine(window_size=2, n_layers=4)
        try:
            engine.run()
            self.assertEqual(executed, [0, 1, 2, 3])
            # With a 2-layer window, each layer is loaded exactly once.
            self.assertEqual(disk.load_counts, [1, 1, 1, 1])
        finally:
            engine.shutdown()

    def test_three_layer_window(self):
        engine, disk, executed, released, _ = self._make_engine(window_size=3, n_layers=5)
        try:
            engine.run()
            self.assertEqual(executed, [0, 1, 2, 3, 4])
            self.assertEqual(disk.load_counts, [1, 1, 1, 1, 1])
        finally:
            engine.shutdown()

    def test_auto_window(self):
        engine, disk, executed, released, _ = self._make_engine(window_size=2, n_layers=4, auto=True)
        try:
            engine.run()
            self.assertEqual(executed, [0, 1, 2, 3])
        finally:
            engine.shutdown()

    def test_eviction_releases_out_of_window_layers(self):
        engine, disk, executed, released, resident = self._make_engine(window_size=2, n_layers=4)
        try:
            engine.run()
            # With a 2-layer window, layer 0 and 1 should be released once the
            # window slides past them.
            self.assertIn(0, released)
            self.assertIn(1, released)
            # The last two layers may still be resident.
            self.assertIn(2, resident)
            self.assertIn(3, resident)
        finally:
            engine.shutdown()

    def test_no_duplicate_loading_across_generation_steps(self):
        # Simulate two generation passes over the same layers. The engine
        # should reuse resident layers rather than reloading them.
        engine, disk, executed, released, _ = self._make_engine(window_size=2, n_layers=4)
        try:
            engine.run()
            loads_after_first = list(disk.load_counts)
            engine.run()
            # Second pass should not reload layers that are still resident.
            # Layer 0/1 were released, so they reload; 2/3 stay resident.
            self.assertEqual(disk.load_counts[2], 1)
            self.assertEqual(disk.load_counts[3], 1)
            self.assertGreaterEqual(disk.load_counts[0], 1)
            self.assertGreaterEqual(disk.load_counts[1], 1)
        finally:
            engine.shutdown()

    def test_loading_failure_is_not_silently_swallowed(self):
        disk = FakeDisk(2)
        layer_names = ["layer.0", "layer.1"]
        resident = {}

        def load_layer(idx):
            if idx == 1:
                raise RuntimeError("disk read failed")
            return disk.load(idx)

        def move_to_device(idx, state):
            resident[idx] = state

        def execute(idx):
            return idx

        def release(idx):
            resident.pop(idx, None)

        manager = AdaptiveLayerManager(AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=2))
        engine = MultiLayerStreamEngine(
            layer_names=layer_names,
            load_layer=load_layer,
            move_to_device=move_to_device,
            execute=execute,
            release=release,
            manager=manager,
        )
        try:
            with self.assertRaises(RuntimeError):
                engine.run()
        finally:
            engine.shutdown()


class TestGenerationCorrectness(unittest.TestCase):
    """Verify the streaming engine produces identical output to a reference
    (non-streamed) execution across all window sizes."""

    def _reference_output(self, n_layers, n_steps):
        """A deterministic reference: each layer adds its index to a running sum."""
        state = 0
        for _ in range(n_steps):
            for i in range(n_layers):
                state += i
        return state

    def _streamed_output(self, window_size, n_layers, n_steps, auto=False):
        disk = FakeDisk(n_layers)
        layer_names = [f"layer.{i}" for i in range(n_layers)]
        resident = {}

        def load_layer(idx):
            return disk.load(idx)

        def move_to_device(idx, state):
            resident[idx] = state

        # Each layer adds its index to a shared accumulator, mimicking a
        # deterministic forward pass.
        acc = {"value": 0}

        def execute(idx):
            acc["value"] += idx
            return acc["value"]

        def release(idx):
            resident.pop(idx, None)

        mode = WindowMode.AUTO if auto else WindowMode.FIXED
        manager = AdaptiveLayerManager(
            AdaptiveLayerManagerConfig(mode=mode, window_size=window_size)
        )
        engine = MultiLayerStreamEngine(
            layer_names=layer_names,
            load_layer=load_layer,
            move_to_device=move_to_device,
            execute=execute,
            release=release,
            manager=manager,
        )
        try:
            for _ in range(n_steps):
                engine.run()
        finally:
            engine.shutdown()
        return acc["value"]

    def test_output_matches_reference_all_window_sizes(self):
        n_layers, n_steps = 4, 3
        expected = self._reference_output(n_layers, n_steps)
        for window in (1, 2, 3):
            self.assertEqual(
                self._streamed_output(window, n_layers, n_steps),
                expected,
                f"window size {window} produced wrong output",
            )

    def test_output_matches_reference_auto_window(self):
        n_layers, n_steps = 4, 3
        expected = self._reference_output(n_layers, n_steps)
        self.assertEqual(
            self._streamed_output(2, n_layers, n_steps, auto=True),
            expected,
        )


class TestInterruptedLoading(unittest.TestCase):
    """Verify graceful handling of an interrupted (cancelled) prefetch load."""

    def test_cancelled_prefetch_falls_back_to_sync_load(self):
        disk = FakeDisk(3)
        layer_names = ["layer.0", "layer.1", "layer.2"]
        resident = {}
        executed = []

        def load_layer(idx):
            return disk.load(idx)

        def move_to_device(idx, state):
            resident[idx] = state

        def execute(idx):
            executed.append(idx)
            return idx

        def release(idx):
            resident.pop(idx, None)

        manager = AdaptiveLayerManager(
            AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=2)
        )
        engine = MultiLayerStreamEngine(
            layer_names=layer_names,
            load_layer=load_layer,
            move_to_device=move_to_device,
            execute=execute,
            release=release,
            manager=manager,
        )
        try:
            # Cancel any pending prefetch before running; the engine must
            # recover by loading synchronously.
            engine._prefetch.cancel_all()
            engine.run()
            self.assertEqual(executed, [0, 1, 2])
            # Every layer still loaded exactly once.
            self.assertEqual(disk.load_counts, [1, 1, 1])
        finally:
            engine.shutdown()


class TestNoDuplicateLoading(unittest.TestCase):
    """Regression tests for Phase 7.1: a resident layer must not be reloaded.

    The execute callback should reuse the weights already loaded by the
    prefetch queue (via get_resident_state) instead of loading them again.
    """

    def _make_engine(self, window_size=2, n_layers=4):
        disk = FakeDisk(n_layers)
        layer_names = [f"layer.{i}" for i in range(n_layers)]
        resident = {}
        executed = []

        def load_layer(idx):
            return disk.load(idx)

        def move_to_device(idx, state):
            resident[idx] = state

        def execute(idx):
            executed.append(idx)
            return idx

        def release(idx):
            resident.pop(idx, None)

        manager = AdaptiveLayerManager(
            AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=window_size)
        )
        engine = MultiLayerStreamEngine(
            layer_names=layer_names,
            load_layer=load_layer,
            move_to_device=move_to_device,
            execute=execute,
            release=release,
            manager=manager,
        )
        return engine, disk

    def test_resident_state_is_available(self):
        engine, disk = self._make_engine()
        try:
            engine.run()
            # After running, the last resident layer's state should be retrievable.
            state = engine.get_resident_state(3)
            self.assertIsNotNone(state)
            self.assertEqual(state["layer"], 3)
        finally:
            engine.shutdown()

    def test_resident_layer_not_reloaded_across_generation_steps(self):
        engine, disk = self._make_engine(window_size=2, n_layers=4)
        try:
            # First pass loads every layer once.
            engine.run()
            loads_after_first = list(disk.load_counts)
            # Second pass: layers 2,3 are still resident (window=2) and must
            # NOT be reloaded.
            engine.run()
            self.assertEqual(disk.load_counts[2], loads_after_first[2])
            self.assertEqual(disk.load_counts[3], loads_after_first[3])
        finally:
            engine.shutdown()

    def test_get_resident_state_returns_none_for_evicted_layer(self):
        engine, disk = self._make_engine(window_size=1, n_layers=4)
        try:
            engine.run()
            # With window=1, only the last layer remains resident.
            self.assertIsNotNone(engine.get_resident_state(3))
            self.assertIsNone(engine.get_resident_state(0))
        finally:
            engine.shutdown()


class TestCacheConsistency(unittest.TestCase):
    """Phase 7.7: get_resident_state must return the correct layer's state.

    Verifies that reusing resident state (the Phase 7.1 fix) does not return a
    stale or cross-contaminated state for a different layer.
    """

    def test_resident_state_matches_layer_index(self):
        disk = FakeDisk(4)
        layer_names = [f"layer.{i}" for i in range(4)]
        resident = {}

        def load_layer(idx):
            return disk.load(idx)

        def move_to_device(idx, state):
            resident[idx] = state

        def execute(idx):
            return idx

        def release(idx):
            resident.pop(idx, None)

        manager = AdaptiveLayerManager(
            AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=2)
        )
        engine = MultiLayerStreamEngine(
            layer_names=layer_names,
            load_layer=load_layer,
            move_to_device=move_to_device,
            execute=execute,
            release=release,
            manager=manager,
        )
        try:
            engine.run()
            # Each resident layer's state must match its own index.
            for idx in engine.manager.resident_layers():
                state = engine.get_resident_state(idx)
                self.assertEqual(state["layer"], idx,
                                 f"layer {idx} returned wrong state")
        finally:
            engine.shutdown()

    def test_prefetch_disabled_loads_synchronously(self):
        """Phase 7.5: with prefetch disabled, layers still load correctly."""
        disk = FakeDisk(3)
        layer_names = [f"layer.{i}" for i in range(3)]
        resident = {}
        executed = []

        def load_layer(idx):
            return disk.load(idx)

        def move_to_device(idx, state):
            resident[idx] = state

        def execute(idx):
            executed.append(idx)
            return idx

        def release(idx):
            resident.pop(idx, None)

        manager = AdaptiveLayerManager(
            AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=2)
        )
        engine = MultiLayerStreamEngine(
            layer_names=layer_names,
            load_layer=load_layer,
            move_to_device=move_to_device,
            execute=execute,
            release=release,
            manager=manager,
        )
        engine.prefetch_enabled = False
        try:
            engine.run()
            self.assertEqual(executed, [0, 1, 2])
            self.assertEqual(disk.load_counts, [1, 1, 1])
        finally:
            engine.shutdown()


if __name__ == "__main__":
    unittest.main()