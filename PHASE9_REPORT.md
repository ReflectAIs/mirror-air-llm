# Phase 9 Report — Persistent Quantized Checkpoints

**Date:** 2026-11-03
**Hardware:** Apple M1 Pro, 16 GB unified memory, MLX 0.32.4 GPU backend
**Branch:** `multi-layer`

---

## 1. Summary

Phase 9 implemented **persistent quantized checkpoints** — converting an FP16
split checkpoint into a separate 8-bit or 4-bit checkpoint stored on disk, one
layer at a time, with a manifest. The runtime loads the quantized checkpoint
directly (no on-the-fly quantization). This delivers **disk savings** and
**quality preservation**, but the measured result is that it does **NOT reduce
runtime memory** on this hardware.

## 2. What Was Implemented

### 2.1 Conversion utility (`air_llm/airllm/quantize_checkpoint.py`)
- `convert_checkpoint()`: converts an FP16 split checkpoint to a quantized
  checkpoint (`.8bit`/`.4bit` directory), processing **one layer at a time**
  (never loading the whole model).
- `load_quantized_layer()`: reconstructs the nested state for
  `nn.QuantizedLinear.update()` from the quantized shards.
- `validate_manifest()`: validates the checkpoint manifest.

### 2.2 Manifest (Phase 9.3)
Each quantized checkpoint has a `manifest.json` recording:
- `conversion_version`, `model_id`, `architecture`, `n_layers`, `n_params`.
- `original_precision` (fp16), `quantization_bits` (4/8), `quantization_group_size`.
- `quantization_scheme` (affine), `tensor_names`.
- `tied_embeddings`, `embedding_name`, `lm_head_name`, `mlx_version`.

### 2.3 Runtime changes (Phase 9.4)
- `AirLLMLlamaMlx` loads from the persistent quantized checkpoint when
  `quantize_bits` is set (via `load_quantized_layer`), skipping on-the-fly
  quantization.
- The FP16 path is unchanged (regression verified).

## 3. Disk Reduction (measured)

| Precision | Checkpoint size | Reduction vs FP16 |
|-----------|-----------------|-------------------|
| FP16 | 269.1 MB | (reference) |
| 8-bit | 143.2 MB | **46.8%** |
| 4-bit | 75.9 MB | **71.8%** |

## 4. Quality Validation (measured)

| Precision | Output matches FP16 |
|-----------|---------------------|
| 8-bit | ✅ byte-identical (all 8 tokens) |
| 4-bit | ❌ diverges at token 4 (135M model) |

**8-bit persistent quantization preserves output exactly.** 4-bit diverges on
the small 135M model (higher quantization error).

## 5. Runtime Memory (measured, SmolLM-135M)

| Precision | Peak RSS (MB) | tok/s |
|-----------|---------------|-------|
| FP16 | 582 | 3.20 |
| 8-bit | 641 | 3.22 |
| 4-bit | 681 | 3.36 |

**Key finding**: Persistent quantized checkpoints do **NOT reduce runtime RSS**
(641/681 vs 582 MB). The quantized weights (uint32-packed + float32
scales/biases) are **larger in memory** than the FP16 originals for these small
matrices, and the `TransformerBlock` object graph is recreated per layer per
token. The disk savings do not translate to runtime memory savings.

## 6. Honest Assessment

- **Persistent quantization delivers disk savings** (46.8% for 8-bit, 71.8% for
  4-bit) — valuable for storage.
- **8-bit preserves quality** (byte-identical output).
- **But it does NOT reduce runtime memory** on this hardware, because the
  quantized weights are not smaller in memory for these small matrices.
- **Throughput is roughly unchanged** (3.20 → 3.22 tok/s for 8-bit).

## 7. Recommended Next Steps

1. **Quantize larger matrices** where the uint32-packing + scales overhead is
  amortized (e.g. 7B+ models with 4096-wide hidden states). The memory benefit
  may appear at larger scale.
2. **Cache `TransformerBlock` objects** per layer to avoid recreating the
  quantized object graph every token (reduces allocation, not weight memory).
3. **Profile MLX attention vs FFN kernels** for the actual compute bottleneck.

## 8. Result Files

- Conversion utility: `air_llm/airllm/quantize_checkpoint.py`
- Quantization test: `benchmarks/test_quantization.py`
- Quantization benchmark: `benchmarks/benchmark_quantization.py`
- Quantized checkpoints: `splitted_model.8bit/`, `splitted_model.4bit/`

## 9. Commits

- `0a8e5fa` — Phase 9.4 persistent quantized checkpoint loading

## 10. Tests

**47/47 unit tests pass.** FP16 path regression verified (produces correct
output). The persistent quantization is a separate, additive code path that
does not affect the FP16 default.