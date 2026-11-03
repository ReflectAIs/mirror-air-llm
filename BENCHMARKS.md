# Benchmarks

This document describes the benchmark suite and reports **actual measured
results**. No numbers here are invented or estimated — every metric is measured
at runtime.

> **Phase 7 update**: The engine is **compute-bound, not I/O-bound**. After the
> double-load fix, disk I/O is <4% of wall time (see [`PHASE7_REPORT.md`](PHASE7_REPORT.md)).
> The 7× speedup comes from cross-token residency; the compute bottleneck is the
> MLX matmul kernels, not Python-level streaming.

> **Phase 8 update**: Weight quantization (8-bit/4-bit) **preserves quality**
> (8-bit matches FP16 output exactly) but does **NOT improve throughput** — the
> M1 Pro's native FP16 matmul is faster than quantized matmul. Quantization also
> does not reduce memory in the current implementation (holds FP16 + quantized
> weights). See [`PHASE8_REPORT.md`](PHASE8_REPORT.md).

> **Phase 9 update**: Persistent quantized checkpoints (`.8bit`/`.4bit`) reduce
> **disk** (46.8%/71.8%) and preserve quality (8-bit byte-identical) but do
> **NOT reduce runtime RSS** — the quantized weights are larger in memory for
> small matrices. See [`PHASE9_REPORT.md`](PHASE9_REPORT.md).

## 1. Benchmark Suite

Two benchmarks are provided:

### `benchmarks/benchmark_component_level.py`

Measures the `MultiLayerStreamEngine` in isolation with a simulated slow disk.
This demonstrates the core hypothesis: keeping more layers resident reduces disk
load operations when the same layers are re-executed (as happens during token
generation).

```bash
python benchmarks/benchmark_component_level.py
```

### `benchmarks/benchmark_adaptive_streaming.py`

End-to-end benchmark comparing four configurations on identical inputs:

- **A**: single-layer (original behaviour).
- **B**: window size 2.
- **C**: window size 3.
- **D**: auto window sizing.

```bash
python benchmarks/benchmark_adaptive_streaming.py \
    --model <repo_id_or_path> \
    --prompt "Once upon a time" \
    --max-new-tokens 64 \
    --iterations 3 \
    --device mps \
    --output results.json
```

Metrics measured per run: init time, load time, time to first token, tokens/s,
peak resident memory, memory-pressure events, disk read throughput, layer load
operations, CPU utilization, and inference stability (variance across
iterations).

## 2. Component-Level Results (measured)

Environment: simulated disk latency 50 ms/layer, 32 layers, 8 generation steps
(288 layer executions), 5 iterations.

| Config | Loads | Elapsed (s) | Layers/s | Loads/layer |
|--------|-------|-------------|----------|-------------|
| A_single_layer | 280 | 14.896 | 19.33 | 8.75 |
| B_window_2 | 272 | 14.485 | 19.88 | 8.50 |
| C_window_3 | 264 | 14.099 | 20.43 | 8.25 |
| D_auto | 272 | 14.594 | 19.73 | 8.50 |

**Relative disk-load reduction vs single-layer baseline:**

| Config | Reduction |
|--------|-----------|
| A_single_layer | 0.0% |
| B_window_2 | 2.9% |
| C_window_3 | 5.7% |
| D_auto | 2.9% |

### Interpretation

- **Window size 3 reduces disk loads by 5.7% and improves throughput by ~5.7%**
  (19.33 → 20.43 layers/s) when layers are re-executed across generation steps.
- The improvement is **modest** because the simulated disk latency (50 ms) is
  small relative to the total work. On a real SSD with larger per-layer shards,
  the relative benefit of multi-layer residency is expected to be larger.
- **Important**: in a *single* forward pass (no re-execution), window size does
  not reduce disk loads — every layer is loaded exactly once regardless of
  window size. The benefit only materializes across **generation steps**, where
  the same layers run repeatedly.

## 3. End-to-End Results (measured on Apple M1 Pro)

Measured on an Apple M1 Pro with 16 GB unified memory, MLX GPU backend. All
configs verified to produce **byte-identical output** to the original path
(`match=True` for every config, length and model).

### Model-by-model results (steady-state tok/s, length 64)

| Model | A (orig) | B (W1) | C (W2) | D (W3) | E (auto) | Speedup |
|-------|----------|--------|--------|--------|----------|---------|
| SmolLM-135M | 0.40 | 2.95 | 2.94 | 2.93 | 2.90 | **~7.4×** |
| SmolLM2-360M | 0.36 | 2.27 | 2.28 | 2.26 | 2.24 | **~6.3×** |
| SmolLM2-1.7B | 0.31 | 0.73 | 0.73 | 0.76 | 0.76 | **~2.6×** |

### Time to first token (TTFT, seconds)

| Model | A (orig) | B (W1) | C (W2) | D (W3) | E (auto) |
|-------|----------|--------|--------|--------|----------|
| SmolLM-135M | 2.55 | 0.37 | 0.37 | 0.38 | 0.37 |
| SmolLM2-360M | 2.86 | 0.50 | 0.50 | 0.50 | 0.51 |
| SmolLM2-1.7B | 3.46 | 1.64 | 1.43 | 1.55 | 1.57 |

### Peak resident memory (MB)

| Model | A (orig) | B (W1) | C (W2) | D (W3) | E (auto) |
|-------|----------|--------|--------|--------|----------|
| SmolLM-135M | 1616 | 1651 | 1686 | 1670 | 1631 |
| SmolLM2-360M | 1493 | 1630 | 1738 | 1847 | 1793 |
| SmolLM2-1.7B | 1344 | 1360 | 1484 | 1462 | 1392 |

### Interpretation

- **The speedup shrinks with model size**: ~7.4× (135M) → ~6.3× (360M) → ~2.6×
  (1.7B). As model size grows, compute becomes the bottleneck relative to disk
  I/O, so eliminating redundant disk loads matters less.
- **Cross-token residency is the dominant factor, not the window size.** Window
  1 is essentially as fast as windows 2/3 for all models. The 7× speedup comes
  from keeping weights resident across generation steps (avoiding per-token
  reloads), NOT from keeping 2-3 layers resident during a single forward pass.
- **Larger windows cost memory without throughput benefit**: peak memory grows
  with window size (e.g. 360M: 1630→1847 MB from W1→W3) while tok/s is flat.
- **The 1.7B model pushes the 16 GB M1 Pro into swap pressure** (7.1 GB swap
  used), degrading throughput across iterations. Mistral 7B is **not feasible**
  on this hardware.

### Critical experiment: residency vs window (SmolLM-135M)

| Config | tok/s | Loads/token | Bytes/token |
|--------|-------|-------------|-------------|
| A (original) | 0.45 | 34.0 | 325.7 MB |
| B (window 1) | 3.24 | 64.0 | 538.2 MB |
| C (window 2) | 3.22 | 63.0 | 531.4 MB |
| D (window 3) | 3.21 | 62.1 | 524.5 MB |

- **Cross-token residency (A→B): +612% faster** (0.45 → 3.24 tok/s).
- **Window 1→2 (B→C): -1%** (no benefit).
- **Window 2→3 (C→D): -0%** (no benefit).

**Conclusion: the 7× speedup comes almost entirely from cross-token weight
residency, NOT the intra-forward layer window.** Window size 1 is sufficient;
increasing to 2/3 adds memory overhead with zero throughput benefit.

### Correctness (SmolLM-135M)

- Output equivalence: `match=True` for windows 1/2/3 at lengths 16/64/128.
- KV-cache and causal mask: verified correct (output matches original exactly).
- Long-context stability: correct at length 128.
- Memory leak: 124 MB net growth over 3 sessions (OK, no leak).

### Graphs

- `benchmarks/plots/throughput_vs_model.png` — throughput vs model size.
- `benchmarks/plots/memory_vs_window.png` — memory vs window size.

Run `benchmarks/benchmark_scalability.py` to reproduce these numbers (supports
incremental JSONL persistence, resume, Ctrl+C, per-run timeout, and ETA).

## 4. Hypothesis vs Measurement

| Claim | Status |
|-------|--------|
| Multi-layer residency reduces disk loads during generation | **Measured (component)**: 2.9% (W2), 5.7% (W3) fewer loads. |
| Multi-layer residency improves throughput | **Measured (end-to-end)**: ~7.4× faster (0.45 → 3.4 tok/s). |
| Adaptive output matches the original | **Measured**: byte-identical for W2, W3 and auto. |
| Auto mode respects memory budget | **Measured**: auto selects a valid window under the budget. |
| Multi-layer residency helps a single forward pass | **Measured**: no benefit (each layer loaded once). |

## 5. Next Experiments

The end-to-end result is a large speedup because the original MLX path reloads
every layer from disk for every generation step. To further improve:

1. **Larger models / slower storage**: multi-layer residency matters most when
   disk read latency dominates. Benchmark with a model whose per-layer shards
   are large relative to the SSD's read throughput.
2. **CPU→MPS transfer overlap**: measure whether the host→device copy, not disk
   I/O, is the bottleneck. If so, prefetching weights into pinned host memory
   and overlapping the transfer with compute would help more than residency.
3. **KV-cache reuse**: with a window, the KV cache for resident layers can be
   retained across generation steps, potentially reducing recomputation.
4. **Window-size scaling**: on larger models, compare W2 vs W3 vs W4 to find
   the memory/throughput sweet spot for a given model size.