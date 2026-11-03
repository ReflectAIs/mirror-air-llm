# AirLLM Adaptive — Architecture

This document describes the architecture of the **Adaptive Multi-Layer Streaming
Engine**, an evolution of AirLLM's original layer-by-layer model streaming.

## 1. Original AirLLM Streaming Architecture

AirLLM loads a large transformer model that does not fit in memory by streaming
it layer-by-layer from disk. The core components are:

| Component | File | Responsibility |
|-----------|------|----------------|
| `AirLLMBaseModel` | [`air_llm/airllm/airllm_base.py`](air_llm/airllm/airllm_base.py) | Builds the model on the `meta` device, installs forward hooks, drives layer streaming. |
| `load_layer` / `clean_memory` | [`air_llm/airllm/utils.py`](air_llm/airllm/utils.py) | Loads a layer's weights from disk; frees memory after eviction. |
| `ModelPersister` | [`air_llm/airllm/persist/model_persister.py`](air_llm/airllm/persist/model_persister.py) | Backend abstraction for reading layer shards (safetensors on CUDA/CPU, MLX on macOS). |
| `AirLLMLlamaMlx` | [`air_llm/airllm/airllm_llama_mlx.py`](air_llm/airllm/airllm_llama_mlx.py) | Apple Silicon MLX-native implementation with its own layer loop. |
| `AutoModel` | [`air_llm/airllm/auto_model.py`](air_llm/airllm/auto_model.py) | Entry point; routes to the correct backend. |

### Execution sequence (CUDA/CPU path)

1. `AutoModel.from_pretrained()` → `AirLLMBaseModel.__init__`.
2. The checkpoint is split into per-layer `.safetensors` shards.
3. `init_model()` builds the real model on the `meta` device (zero memory).
4. `_install_streaming_hooks()` registers forward pre/post hooks on every module.
5. During `generate()`, each module's pre-hook loads its weights from disk; the
   post-hook evicts them back to `meta` and calls `clean_memory()`.

### Layer lifecycle (original)

- **Pre-hook**: load the layer's weights from disk → move to device → submit the
  *next* layer's load to a single-worker `ThreadPoolExecutor`.
- **Post-hook**: evict the layer back to `meta`, then `clean_memory()`.
- **Prefetch**: exactly one layer ahead, via a single future.

### Apple Silicon (MLX) path

The macOS path is a **separate engine**. `AirLLMLlamaMlx.model_generate()`
implements a manual loop that, for each layer: loads it via the MLX persister,
executes it, then `del l; gc.collect()`. There is **no prefetching and no
multi-layer residency** in the original MLX path.

## 2. Adaptive Multi-Layer Streaming Architecture

The adaptive engine adds three new backend-agnostic components and integrates
them into the MLX path (and is designed to be integrated into the CUDA path the
same way).

### New components

| Component | File | Responsibility |
|-----------|------|----------------|
| `AdaptiveLayerManager` | [`air_llm/airllm/adaptive_layer_manager.py`](air_llm/airllm/adaptive_layer_manager.py) | Tracks memory, estimates layer sizes, tracks residency, selects the window size, decides prefetch/eviction. |
| `PrefetchQueue` | [`air_llm/airllm/prefetch_queue.py`](air_llm/airllm/prefetch_queue.py) | Bounded, cancellable asynchronous layer loader. |
| `MultiLayerStreamEngine` | [`air_llm/airllm/multi_layer_stream.py`](air_llm/airllm/multi_layer_stream.py) | Drives the sliding-window residency, ordering, prefetch and eviction. |
| Memory providers | [`air_llm/airllm/memory_providers.py`](air_llm/airllm/memory_providers.py) | Real host/unified-memory and on-disk shard-size measurements. |

### Data flow

```
Inference thread                          Prefetch worker thread(s)
     |                                            |
     | execute_layer(idx)                         |
     |   |-- ensure resident (load if needed)     |
     |   |-- mark executing                       |
     |   |-- run forward pass  <----------------> PrefetchQueue.get(idx)
     |   |-- mark execution done                  |
     |   |-- evict out-of-window layers           |
     |   |-- prefetch next layer ----------------> PrefetchQueue.submit(idx+1)
     |                                            |   |-- load from disk
     |                                            |   |-- put result
```

### Sliding-window behaviour

With a window size of `W`, the engine keeps up to `W` consecutive layers
resident. As execution advances, the oldest layer is released once it slides out
of the window, and the next layer is prefetched asynchronously if memory
permits.

```
Window 1:  [L0, L1] resident   -> execute L0, L1; prefetch L2
Window 2:  [L1, L2] resident   -> execute L2; release L0; prefetch L3
Window 3:  [L2, L3] resident   -> execute L3; release L1; prefetch L4
```

### Memory accounting

The `AdaptiveLayerManager` does **not** base decisions on free system memory
alone. It accounts for:

- **Model weights**: per-layer on-disk shard sizes (via `shard_size_provider`).
- **Activations / KV cache / temporaries**: a configurable working-set allowance
  (`working_set_fraction` of the layer weight size, plus `set_working_set_bytes`).
- **Safety reserve**: a configurable reserve (default 4 GiB) kept free to avoid
  OOM crashes.

The effective window size in `AUTO` mode is the largest `W ≤ max_resident_layers`
such that the projected resident weights + working set fit within the memory
budget after the safety reserve.

## 3. Backend Abstraction

The adaptive components are **backend-agnostic** (pure Python + optional
`psutil`). Each engine supplies thin callbacks:

- `load_layer(idx)` — read a layer's state dict from disk.
- `move_to_device(idx, state)` — move weights onto the accelerator.
- `execute(idx)` — run the layer's forward pass.
- `release(idx)` — free the layer's weights.

This keeps NVIDIA CUDA support untouched while enabling multi-layer residency on
Apple Silicon.

## 4. Potential Bottlenecks (original)

1. Synchronous load of the first layer (no warm prefetch).
2. Single-layer residency → every layer loaded and freed per pass.
3. No overlap of I/O with compute beyond one layer.
4. `clean_memory()` (gc + `malloc_trim`) after every layer.
5. MLX path has zero prefetching.
6. No memory-pressure awareness → OOM risk on 16 GB unified memory.

## 5. Modification Points

- **MLX path** ([`airllm_llama_mlx.py`](air_llm/airllm/airllm_llama_mlx.py)):
  added `adaptive_streaming`, `window_size`, `max_resident_layers`,
  `memory_safety_reserve_gb`, `prefetch_distance`, `auto_window` constructor
  params; added `_build_adaptive_engine()` and adaptive branches in
  `model_generate()`.
- **CUDA path** ([`airllm_base.py`](air_llm/airllm/airllm_base.py)): designed to
  be integrated the same way (replace the single-future prefetch with the
  `MultiLayerStreamEngine`); not yet wired to preserve the original path.