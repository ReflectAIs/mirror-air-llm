# Phase 8 Report — Quantization and MLX Inference Optimization

**Date:** 2026-11-03
**Hardware:** Apple M1 Pro, 16 GB unified memory, MLX 0.32.4 GPU backend
**Branch:** `multi-layer`

---

## 1. Summary

Phase 8 investigated weight quantization and MLX inference optimization. It
implemented **working 8-bit and 4-bit quantization** for the MLX path (via
`nn.QuantizedLinear` and `mx.quantize`), validated quality, and measured the
actual impact. The evidence-based conclusion is that **quantization preserves
quality but does NOT improve throughput or reduce memory in the current
implementation** — the M1 Pro's native FP16 matmul is faster than quantized
matmul, and holding both FP16 + quantized weights negates the memory benefit.

## 2. Memory Audit (8.0)

| Metric | Value (measured) |
|--------|------------------|
| SmolLM2-1.7B checkpoint size | 3422.8 MB |
| Total parameters | 1,711,376,384 |
| Weight dtype | FP16 (2 bytes/param) |
| Process RSS delta on load | 96 MB (lazy loading — only resident window in memory) |
| MLX `get_active_memory`/`get_peak_memory` | **0 bytes** (unreliable in MLX 0.32.4) |
| Theoretical FP16 storage | 3423 MB |
| Theoretical 8-bit storage | 1711 MB |
| Theoretical 4-bit storage | 856 MB |

**Key finding**: The MLX memory APIs return ~0 regardless of allocation, so the
earlier "234 MB MLX peak" was misleading. The adaptive engine's lazy loading
means the full model is never fully resident — only the current window of
layers. This is why the 3.4 GB 1.7B model runs on 16 GB.

## 3. MLX Quantization Audit (8.1)

MLX 0.32.4 provides native quantization:
- `nn.QuantizedLinear(input_dims, output_dims, bias, group_size, bits, mode)`.
- `mx.quantize(w, bits, group_size)` → `[w, scales, biases]` (w is uint32).
- `mx.dequantize(w, scales, biases, group_size, bits)`.

Measured quantization error (random weights): 8-bit = 0.0046, 4-bit = 0.0778.

## 4. Quantization Implementation (8.2)

Added `quantize_bits`/`quantize_group_size` to `ModelArgs` and
`AirLLMLlamaMlx.__init__`. When set:
- `Attention`/`FeedForward` use `nn.QuantizedLinear` instead of `nn.Linear`.
- The `execute` callback quantizes each layer's weights via `_quantize_state`
  (recursive, quantizes only 2D Linear weights, leaves 1D norm weights as-is).

## 5. Quality Validation (8.3)

| Model | 8-bit match | 4-bit match |
|-------|-------------|-------------|
| SmolLM-135M | ✅ match=True | ❌ diverges at token 4 |
| SmolLM2-1.7B | ✅ match=True | ✅ match=True |

**8-bit quantization preserves output exactly on both models.** 4-bit preserves
output on the 1.7B but diverges on the smaller 135M (more sensitive to
quantization error).

## 6. KV-Cache Investigation (8.4)

| Model | KV-cache size |
|-------|---------------|
| SmolLM-135M | 22 KB/token (23.6 MB per 1024 tokens) |
| SmolLM2-360M | 64 KB/token (67.1 MB per 1024 tokens) |
| SmolLM2-1.7B | 96 KB/token (100.7 MB per 1024 tokens) |

**The KV-cache is small and NOT a bottleneck.** It stays FP16 (correct — KV-cache
quantization is lossy). The earlier measured "5.5 MB/token RSS growth" was
dominated by MLX lazy-evaluation graph accumulation, not the actual KV-cache
tensor.

## 7. Quantized Matmul Measurement (8.5)

Measured on SmolLM2-1.7B (8 tokens, window-1):

| Precision | tok/s |
|-----------|-------|
| FP16 | 0.65 |
| 8-bit | 0.60 |
| 4-bit | 0.56 |

**Quantization is SLOWER than FP16** on the M1 Pro. The M1 Pro's GPU has native
FP16 matmul (highly optimized by MLX), while quantized matmul requires
dequantization (scales/biases) during the forward pass, adding overhead.

## 8. Benchmark Matrix (8.6)

Measured on SmolLM-135M (16 tokens, window-1):

| Precision | tok/s | Peak RSS (MB) | Match FP16 |
|-----------|-------|---------------|------------|
| FP16 | 3.16 | 689 | (reference) |
| 8-bit | 3.14 | 731 | ✅ |
| 4-bit | 3.14 | 772 | ❌ |

**Key finding**: Quantization does NOT reduce memory in the current
implementation — it **increases** it (731/772 vs 689 MB). This is because
`_quantize_state` creates the quantized weights **in addition to** the FP16
weights already loaded into `_resident_state`. Both are held in memory.

## 9. Honest Assessment

- **8-bit quantization preserves quality** (byte-identical output on both
  models) — a real, useful result.
- **But quantization does NOT help on this hardware**: it's slower than FP16
  (dequantization overhead) and does not reduce memory in the current
  implementation (holds FP16 + quantized weights).
- **To actually save memory**, quantized shards must be **persisted** (so only
  quantized weights are ever loaded), which is a larger change beyond the
  current scope.
- **The M1 Pro's native FP16 matmul is the right choice** for throughput. The
  engine is compute-bound, and FP16 is the fastest precision available.

## 10. Recommended Next Steps

1. **Persist quantized shards** (quantize once at split time, store `.mlx.npz`
   with quantized weights) so only quantized weights are in memory. This is the
   only way to realize quantization's memory benefit.
2. **Profile MLX attention vs FFN kernels** to find if a specific kernel can be
   optimized (e.g. fused attention) — the compute bottleneck is kernel-bound.
3. **Test on a larger-memory machine** (M1 Max 64 GB) to remove swap pressure
   and re-measure the 1.7B+ speedup without memory constraints.

## 11. Result Files

- Quantization test: `benchmarks/test_quantization.py`
- Quantization benchmark: `benchmarks/benchmark_quantization.py`
- Memory audit: `benchmarks/memory_audit.py`
- Implementation: `air_llm/airllm/airllm_llama_mlx.py` (`_quantize_state`,
  `_make_linear`, `quantize_bits` params)

## 12. Commits

- `6320904` — Phase 8.6 quantization benchmark matrix
- (earlier) Phase 8.2 quantization implementation