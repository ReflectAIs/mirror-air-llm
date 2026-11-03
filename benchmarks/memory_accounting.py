"""Accurate memory accounting (Phase 7.3).

Measures where memory goes during generation:
    * Process RSS (resident set size).
    * MLX GPU/unified memory allocation (via mx.metal or mx.get_memory).
    * KV-cache growth across tokens.
    * Swap usage.
    * The AdaptiveLayerManager's own memory estimate (for comparison).

Usage:
    python benchmarks/memory_accounting.py --model HuggingFaceTB/SmolLM-135M --length 32
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "air_llm"))

import mlx.core as mx
import psutil
from airllm.auto_model import AutoModel

PROMPT = "Once upon a time in a small village, there lived a curious young girl named Lily."


def mlx_memory_mb():
    """Best-effort MLX memory usage in MB."""
    try:
        # MLX exposes peak memory via mx.metal if available.
        if hasattr(mx, "metal"):
            return mx.metal.get_peak_memory() / (1024 * 1024)
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM-135M")
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--window", type=int, default=2)
    args = parser.parse_args()

    process = psutil.Process()
    gc.collect()
    rss_baseline = process.memory_info().rss / (1024 * 1024)
    swap_baseline = psutil.swap_memory().used / (1024 * 1024)

    model = AutoModel.from_pretrained(
        args.model, device="mps", adaptive_streaming=True,
        window_size=args.window, auto_window=False,
    )
    input_ids = model.tokenizer(PROMPT, return_tensors="np")["input_ids"]

    # Sample memory at each token.
    rss_samples = []
    swap_samples = []
    gen = model.model_generate(mx.array(input_ids), temperature=0)
    for i in range(args.length):
        next(gen)
        rss_samples.append(process.memory_info().rss / (1024 * 1024))
        swap_samples.append(psutil.swap_memory().used / (1024 * 1024))

    rss_final = process.memory_info().rss / (1024 * 1024)
    swap_final = psutil.swap_memory().used / (1024 * 1024)

    # Manager's own estimate.
    mgr_est = 0
    if model.adaptive_manager is not None:
        mgr_est = model.adaptive_manager._resident_bytes() / (1024 * 1024)

    try:
        model.shutdown()
    except AttributeError:
        pass
    del model
    gc.collect()

    print(f"\nModel: {args.model}")
    print(f"Generated {args.length} tokens\n")
    print(f"{'Metric':<28}{'Value':>12}")
    print("-" * 42)
    print(f"{'RSS baseline (MB)':<28}{rss_baseline:>12.0f}")
    print(f"{'RSS final (MB)':<28}{rss_final:>12.0f}")
    print(f"{'RSS growth (MB)':<28}{rss_final - rss_baseline:>12.0f}")
    print(f"{'Peak RSS during gen (MB)':<28}{max(rss_samples):>12.0f}")
    print(f"{'Swap baseline (MB)':<28}{swap_baseline:>12.0f}")
    print(f"{'Swap final (MB)':<28}{swap_final:>12.0f}")
    print(f"{'Swap growth (MB)':<28}{swap_final - swap_baseline:>12.0f}")
    print(f"{'MLX peak memory (MB)':<28}{mlx_memory_mb():>12.0f}")
    print(f"{'Manager resident est (MB)':<28}{mgr_est:>12.0f}")

    # KV-cache growth: RSS growth per token in the steady state.
    if len(rss_samples) > 2:
        growth_per_token = (rss_samples[-1] - rss_samples[0]) / (len(rss_samples) - 1)
        print(f"{'RSS growth/token (MB)':<28}{growth_per_token:>12.2f}")


if __name__ == "__main__":
    main()