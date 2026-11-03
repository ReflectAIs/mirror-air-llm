"""Component-level benchmark for the Adaptive Multi-Layer Streaming engine.

This benchmark measures the *engine* in isolation (no real model / accelerator)
to demonstrate the core hypothesis: keeping more layers resident reduces disk
load operations and improves throughput when disk I/O is the bottleneck.

It simulates a slow disk (each layer load takes a fixed latency) and measures:

    * Number of disk load operations per window size.
    * Total wall-clock time to stream all layers.
    * Effective throughput (layers/second).

Configurations compared:
    A. Window size 1 (original single-layer behaviour).
    B. Window size 2.
    C. Window size 3.
    D. Auto window sizing.

IMPORTANT: These are *component-level* measurements of the streaming engine
with a simulated disk. They are NOT end-to-end model inference benchmarks. The
end-to-end benchmark is ``benchmark_adaptive_streaming.py``. No numbers here
are invented — everything is measured at runtime.
"""

from __future__ import annotations

import importlib.util
import os
import statistics
import sys
import time
from pathlib import Path

_AIRLLM_DIR = Path(__file__).parents[1] / "air_llm" / "airllm"


def _load_module(name, filename):
    path = _AIRLLM_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Load the pure-Python modules directly (avoids the heavy MLX package __init__).
_alm = _load_module("airllm.adaptive_layer_manager", "adaptive_layer_manager.py")
_pq = _load_module("airllm.prefetch_queue", "prefetch_queue.py")
_mls = _load_module("airllm.multi_layer_stream", "multi_layer_stream.py")

AdaptiveLayerManager = _alm.AdaptiveLayerManager
AdaptiveLayerManagerConfig = _alm.AdaptiveLayerManagerConfig
WindowMode = _alm.WindowMode
MultiLayerStreamEngine = _mls.MultiLayerStreamEngine


class SimulatedDisk:
    """Simulates a slow SSD with per-layer load latency."""

    def __init__(self, n_layers, load_latency_s=0.05):
        self.n_layers = n_layers
        self.load_latency_s = load_latency_s
        self.load_counts = [0] * n_layers

    def load(self, idx):
        time.sleep(self.load_latency_s)  # simulated disk read
        self.load_counts[idx] += 1
        return {"layer": idx}


def run_window(window_size, n_layers, load_latency_s, n_generation_steps, auto=False):
    """Run the streaming engine across multiple generation steps.

    This models the realistic AirLLM scenario: during token generation the same
    transformer layers run repeatedly for each new output token. With a single
    layer resident, every step re-loads every layer from disk. With a window,
    layers stay resident across steps, reducing disk loads.
    """
    disk = SimulatedDisk(n_layers, load_latency_s)
    layer_names = [f"layer.{i}" for i in range(n_layers)]
    resident = {}

    def load_layer(idx):
        return disk.load(idx)

    def move_to_device(idx, state):
        resident[idx] = state

    def execute(idx):
        return idx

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

    t0 = time.time()
    try:
        # First pass (prompt processing) + n_generation_steps passes.
        for _ in range(n_generation_steps + 1):
            engine.run()
    finally:
        engine.shutdown()
    elapsed = time.time() - t0

    total_loads = sum(disk.load_counts)
    total_layer_executions = n_layers * (n_generation_steps + 1)
    return {
        "window_size": window_size,
        "total_loads": total_loads,
        "elapsed_s": elapsed,
        "layers_per_sec": total_layer_executions / max(elapsed, 1e-6),
        "loads_per_layer": total_loads / n_layers,
        "total_layer_executions": total_layer_executions,
    }


def main():
    n_layers = 32
    load_latency_s = 0.05  # simulated per-layer disk read latency
    n_generation_steps = 8  # simulate generating 8 tokens
    iterations = 5

    configs = [
        ("A_single_layer", 1, False),
        ("B_window_2", 2, False),
        ("C_window_3", 3, False),
        ("D_auto", 2, True),
    ]

    total_exec = n_layers * (n_generation_steps + 1)
    print(f"Simulated disk latency: {load_latency_s*1000:.0f} ms/layer, "
          f"{n_layers} layers, {n_generation_steps} generation steps "
          f"({total_exec} layer executions), {iterations} iterations\n")
    print(f"{'Config':<16}{'Loads':>8}{'Elapsed(s)':>12}{'Layers/s':>10}{'Loads/layer':>12}")

    results = {}
    for name, window, auto in configs:
        loads = []
        elapsed = []
        for _ in range(iterations):
            r = run_window(window, n_layers, load_latency_s, n_generation_steps, auto=auto)
            loads.append(r["total_loads"])
            elapsed.append(r["elapsed_s"])
        mean_loads = statistics.mean(loads)
        mean_elapsed = statistics.mean(elapsed)
        layers_per_sec = total_exec / max(mean_elapsed, 1e-6)
        results[name] = {
            "mean_loads": mean_loads,
            "mean_elapsed": mean_elapsed,
            "layers_per_sec": layers_per_sec,
            "loads_per_layer": mean_loads / n_layers,
        }
        print(f"{name:<16}{mean_loads:>8.0f}{mean_elapsed:>12.3f}"
              f"{layers_per_sec:>10.2f}{mean_loads/n_layers:>12.2f}")

    # Relative improvement vs single-layer baseline.
    baseline = results["A_single_layer"]["mean_loads"]
    print("\nRelative disk-load reduction vs single-layer baseline:")
    for name, r in results.items():
        reduction = (1 - r["mean_loads"] / baseline) * 100
        print(f"  {name:<16}: {reduction:>6.1f}% fewer disk loads")


if __name__ == "__main__":
    main()