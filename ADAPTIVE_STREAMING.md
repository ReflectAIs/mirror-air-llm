# Adaptive Multi-Layer Streaming

This document describes the `AdaptiveLayerManager`, the sliding-window loading
pipeline, and asynchronous prefetching.

> **Phase 7 update**: The MLX path disables the background prefetch worker
> (`prefetch_enabled = False`) because MLX loading creates thread-bound lazy
> arrays that cannot be evaluated in the main thread. Layers load synchronously
> in the main thread, which is safe and correct. The `prefetch_distance`
> configuration is now enforced (0 disables prefetching). See
> [`PHASE7_REPORT.md`](PHASE7_REPORT.md).

> **Phase 8 update**: Weight quantization is supported via `quantize_bits`
> (4 or 8) and `quantize_group_size`. It preserves output quality (8-bit matches
> FP16 exactly) but is **slower than FP16** on Apple Silicon and does not reduce
> memory in the current implementation. See [`PHASE8_REPORT.md`](PHASE8_REPORT.md).

> **Phase 9 update**: Persistent quantized checkpoints are supported via
> `air_llm/airllm/quantize_checkpoint.py` (`convert_checkpoint`). Convert an
> FP16 checkpoint to `.8bit`/`.4bit` once, then load it with `quantize_bits`.
> This reduces disk (46.8%/71.8%) and preserves quality (8-bit byte-identical)
> but does not reduce runtime RSS on small matrices. See
> [`PHASE9_REPORT.md`](PHASE9_REPORT.md).

## 1. Configuration

All values are configurable via `AdaptiveLayerManagerConfig`:

| Option | Default | Description |
|--------|---------|-------------|
| `mode` | `FIXED` | `FIXED` (use `window_size`) or `AUTO` (select from memory). |
| `window_size` | `2` | Number of resident layers in fixed mode. |
| `max_resident_layers` | `3` | Hard cap on resident layers. |
| `memory_safety_reserve_bytes` | `4 GiB` | Memory kept free to avoid OOM. |
| `prefetch_distance` | `1` | Layers ahead to prefetch. |
| `eviction_strategy` | `SLIDING_WINDOW` | How resident layers are released. |
| `resident_memory_fraction` | `0.5` | Fraction of usable memory committed to resident weights (auto mode). |
| `working_set_fraction` | `0.25` | Estimated activations/KV/temp overhead as a fraction of layer weight size. |

### MLX constructor parameters

When using `AirLLMLlamaMlx` (Apple Silicon), pass:

```python
from airllm.auto_model import AutoModel

model = AutoModel.from_pretrained(
    "meta-llama/Llama-2-7b-chat-hf",
    device="mps",
    adaptive_streaming=True,      # enable the adaptive engine
    window_size=2,                # fixed window size (ignored if auto_window=True)
    max_resident_layers=3,        # hard cap
    memory_safety_reserve_gb=4,   # safety reserve
    prefetch_distance=1,          # prefetch distance
    auto_window=False,            # True to auto-select the window from memory
)
```

## 2. Window Sizes

- **Window size 1**: original single-layer behaviour — each layer is loaded,
  executed, and released before the next.
- **Window size 2**: two consecutive layers resident; the next layer is
  prefetched while the current one executes.
- **Window size 3**: three consecutive layers resident.
- **Auto**: the manager picks the largest window that fits the memory budget.

## 3. Memory Accounting

The manager accounts for model weights, activations, KV cache, temporary
tensors, and a safety reserve. It does **not** rely on free system memory alone.

- **Weights**: from on-disk shard sizes (`shard_size_provider`).
- **Working set**: `working_set_fraction` of the layer weight size, plus any
  explicit `set_working_set_bytes()`.
- **Safety reserve**: `memory_safety_reserve_bytes` (default 4 GiB).

In `AUTO` mode, the effective window is the largest `W` such that:

```
resident_weights(W) + working_set <= (available - safety_reserve) * resident_memory_fraction
```

## 4. Prefetching

The `PrefetchQueue` provides:

- **Bounded queue**: at most `max_queue_size` pending jobs; excess requests are
  dropped (never blocking inference).
- **Cancellation**: `cancel(idx)` and `cancel_all()` discard stale jobs.
- **Graceful shutdown**: `shutdown()` drains in-flight work and joins workers.
- **Synchronous fallback**: `get(idx)` loads synchronously if the layer was not
  prefetched or was cancelled.

Prefetching cannot starve inference: the inference thread only calls
`PrefetchQueue.get()` when it needs a layer, and the queue is bounded.

## 5. Correctness Guarantees

- **Layer ordering**: layers execute strictly sequentially.
- **No duplicate loading**: the manager tracks residency and loading state.
- **No eviction while executing**: the manager refuses to evict an executing layer.
- **Tensors remain valid**: a layer is only released after it slides out of the
  window and is not executing.
- **Graceful failure**: loading failures propagate (not silently swallowed);
  cancelled prefetches fall back to synchronous loading.

## 6. Limitations

- The adaptive engine is wired into the **MLX (Apple Silicon) path**. The CUDA
  path still uses the original single-layer prefetch; the same engine can be
  integrated there without changing its interface.
- The engine does **not** run dependent transformer layers concurrently — it
  overlaps I/O with compute, not layer execution.
- Memory estimates are lower bounds (shard sizes); actual resident footprint may
  be higher due to runtime allocations.