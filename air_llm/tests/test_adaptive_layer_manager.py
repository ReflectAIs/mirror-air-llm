"""Unit tests for the AdaptiveLayerManager (Phase 2).

These tests are dependency-light (no torch / MLX required) and verify the
memory-tracking, window-sizing, residency, duplicate-prevention and eviction
logic in isolation.

The module is loaded directly from its file path (rather than through the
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


_alm = _load_module("airllm.adaptive_layer_manager", "adaptive_layer_manager.py")

AdaptiveLayerManager = _alm.AdaptiveLayerManager
AdaptiveLayerManagerConfig = _alm.AdaptiveLayerManagerConfig
EvictionStrategy = _alm.EvictionStrategy
LayerState = _alm.LayerState
MemorySnapshot = _alm.MemorySnapshot
WindowMode = _alm.WindowMode


def make_manager(config=None, memory=None, layer_sizes=None):
    """Build a manager with optional memory and layer-size providers."""
    if layer_sizes is not None:
        def size_provider(idx):
            return layer_sizes.get(idx, 0)
    else:
        size_provider = None

    def mem_provider():
        if memory is None:
            return MemorySnapshot(total_bytes=0, available_bytes=0, used_bytes=0)
        return memory

    return AdaptiveLayerManager(
        config=config,
        memory_provider=mem_provider,
        layer_size_provider=size_provider,
    )


class TestWindowSizeSelection(unittest.TestCase):
    def test_fixed_window_size_1(self):
        m = make_manager(AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=1))
        m.register_layers(["l0", "l1", "l2"])
        self.assertEqual(m.current_window_size(), 1)

    def test_fixed_window_size_2(self):
        m = make_manager(AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=2))
        m.register_layers(["l0", "l1", "l2"])
        self.assertEqual(m.current_window_size(), 2)

    def test_fixed_window_size_3(self):
        m = make_manager(AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=3))
        m.register_layers(["l0", "l1", "l2"])
        self.assertEqual(m.current_window_size(), 3)

    def test_auto_window_uses_memory_budget(self):
        # 16GB total, 12GB available, 4GB reserve -> 8GB usable, 50% -> 4GB budget.
        # Each layer is 2GB, so at most 2 layers fit.
        memory = MemorySnapshot(total_bytes=16 * 1024**3, available_bytes=12 * 1024**3, used_bytes=4 * 1024**3)
        m = make_manager(
            AdaptiveLayerManagerConfig(mode=WindowMode.AUTO, max_resident_layers=3),
            memory=memory,
            layer_sizes={0: 2 * 1024**3, 1: 2 * 1024**3, 2: 2 * 1024**3},
        )
        m.register_layers(["l0", "l1", "l2"])
        self.assertEqual(m.current_window_size(), 2)

    def test_auto_window_three_layers_fit(self):
        # 16GB total, 14GB available, 4GB reserve -> 10GB usable, 50% -> 5GB budget.
        # Each layer is 1GB, so 3 layers fit.
        memory = MemorySnapshot(total_bytes=16 * 1024**3, available_bytes=14 * 1024**3, used_bytes=2 * 1024**3)
        m = make_manager(
            AdaptiveLayerManagerConfig(mode=WindowMode.AUTO, max_resident_layers=3),
            memory=memory,
            layer_sizes={0: 1024**3, 1: 1024**3, 2: 1024**3},
        )
        m.register_layers(["l0", "l1", "l2"])
        self.assertEqual(m.current_window_size(), 3)

    def test_auto_window_falls_back_to_default_when_no_memory(self):
        # No memory provider -> cannot measure -> use configured default (2).
        m = make_manager(AdaptiveLayerManagerConfig(mode=WindowMode.AUTO, window_size=2))
        m.register_layers(["l0", "l1", "l2"])
        self.assertEqual(m.current_window_size(), 2)


class TestResidencyTracking(unittest.TestCase):
    def setUp(self):
        self.m = make_manager(AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=2))
        self.m.register_layers(["l0", "l1", "l2", "l3"])

    def test_initial_state_not_loaded(self):
        self.assertFalse(self.m.is_resident(0))
        self.assertEqual(self.m.resident_count(), 0)

    def test_mark_resident_tracks_order(self):
        self.m.mark_loading(0)
        self.m.mark_resident(0)
        self.m.mark_loading(1)
        self.m.mark_resident(1)
        self.assertEqual(self.m.resident_layers(), [0, 1])
        self.assertEqual(self.m.resident_count(), 2)

    def test_duplicate_loading_prevented(self):
        self.m.mark_loading(0)
        # Second mark_loading is a no-op (already loading).
        self.m.mark_loading(0)
        self.assertTrue(self.m.is_loading(0))

    def test_executing_layer_not_evictable(self):
        self.m.mark_loading(0)
        self.m.mark_resident(0)
        self.m.mark_executing(0)
        # Window is [0,1]; layer 0 is at the window start so not evictable anyway.
        self.assertEqual(self.m.layers_to_evict(0), [])
        self.assertTrue(self.m.is_executing(0))

    def test_evict_only_out_of_window(self):
        # Load layers 0,1,2 with window=2. After executing layer 2, layer 0
        # should be evictable but layer 1 (still in window) should not.
        for i in (0, 1, 2):
            self.m.mark_loading(i)
            self.m.mark_resident(i)
        to_evict = self.m.layers_to_evict(2)
        self.assertIn(0, to_evict)
        self.assertNotIn(1, to_evict)
        self.assertNotIn(2, to_evict)

    def test_mark_released_removes_from_resident(self):
        self.m.mark_loading(0)
        self.m.mark_resident(0)
        self.m.mark_released(0)
        self.assertFalse(self.m.is_resident(0))
        self.assertEqual(self.m.resident_count(), 0)


class TestPrefetchDecisions(unittest.TestCase):
    def setUp(self):
        self.m = make_manager(AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=2))
        self.m.register_layers(["l0", "l1", "l2", "l3"])

    def test_should_prefetch_when_room(self):
        # Nothing resident yet, window=2 -> should prefetch layer 1.
        self.assertTrue(self.m.should_prefetch(0))
        self.assertEqual(self.m.next_prefetch_target(0), 1)

    def test_no_prefetch_when_window_full(self):
        for i in (0, 1):
            self.m.mark_loading(i)
            self.m.mark_resident(i)
        # Window (2) is full -> no prefetch.
        self.assertFalse(self.m.should_prefetch(0))
        self.assertIsNone(self.m.next_prefetch_target(0))

    def test_no_prefetch_past_last_layer(self):
        self.m.register_layers(["l0", "l1"])
        self.assertFalse(self.m.should_prefetch(1))
        self.assertIsNone(self.m.next_prefetch_target(1))

    def test_no_prefetch_duplicate(self):
        self.m.mark_loading(1)
        # Layer 1 already loading -> no prefetch target.
        self.assertIsNone(self.m.next_prefetch_target(0))


class TestMemoryPressure(unittest.TestCase):
    def test_memory_pressure_detected(self):
        memory = MemorySnapshot(total_bytes=16 * 1024**3, available_bytes=2 * 1024**3, used_bytes=14 * 1024**3)
        m = make_manager(
            AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=2),
            memory=memory,
        )
        m.register_layers(["l0", "l1"])
        # 2GB available < 4GB reserve -> pressure.
        self.assertTrue(m.memory_pressure())

    def test_no_memory_pressure_when_plenty(self):
        memory = MemorySnapshot(total_bytes=16 * 1024**3, available_bytes=12 * 1024**3, used_bytes=4 * 1024**3)
        m = make_manager(
            AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=2),
            memory=memory,
        )
        m.register_layers(["l0", "l1"])
        self.assertFalse(m.memory_pressure())

    def test_can_load_respects_reserve(self):
        # 16GB total, 5GB available, 4GB reserve -> 1GB usable. A 2GB layer
        # would exceed the budget -> cannot load.
        memory = MemorySnapshot(total_bytes=16 * 1024**3, available_bytes=5 * 1024**3, used_bytes=11 * 1024**3)
        m = make_manager(
            AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=2),
            memory=memory,
            layer_sizes={0: 2 * 1024**3},
        )
        m.register_layers(["l0", "l1"])
        self.assertFalse(m.can_load(0))

    def test_can_load_within_budget(self):
        memory = MemorySnapshot(total_bytes=16 * 1024**3, available_bytes=10 * 1024**3, used_bytes=6 * 1024**3)
        m = make_manager(
            AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=2),
            memory=memory,
            layer_sizes={0: 2 * 1024**3},
        )
        m.register_layers(["l0", "l1"])
        self.assertTrue(m.can_load(0))


class TestConfigValidation(unittest.TestCase):
    def test_invalid_window_size_rejected(self):
        with self.assertRaises(ValueError):
            make_manager(AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=0))

    def test_window_exceeds_max_rejected(self):
        with self.assertRaises(ValueError):
            make_manager(
                AdaptiveLayerManagerConfig(mode=WindowMode.FIXED, window_size=3, max_resident_layers=2)
            )

    def test_negative_prefetch_distance_rejected(self):
        with self.assertRaises(ValueError):
            make_manager(AdaptiveLayerManagerConfig(prefetch_distance=-1))


if __name__ == "__main__":
    unittest.main()