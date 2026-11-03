"""Phase 8.6: quantization benchmark matrix.

Measures, for each model at FP16/8-bit/4-bit (window-1):
    * Throughput (tok/s).
    * Peak RSS (memory).
    * Output correctness vs FP16 reference.

The key question: does quantization reduce memory without hurting quality,
and does it affect throughput?

Usage:
    python benchmarks/benchmark_quantization.py \
        --models HuggingFaceTB/SmolLM-135M,HuggingFaceTB/SmolLM2-1.7B-Instruct \
        --length 16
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


def run(model_name, bits, length):
    """Run one (model, bits) config, return (tok_s, peak_rss_mb, tokens)."""
    process = psutil.Process()
    gc.collect()
    model = AutoModel.from_pretrained(
        model_name, device="mps", adaptive_streaming=True,
        window_size=1, auto_window=False, quantize_bits=bits,
    )
    input_ids = model.tokenizer(PROMPT, return_tensors="np")["input_ids"]

    t0 = time.perf_counter()
    gen = model.model_generate(mx.array(input_ids), temperature=0)
    tokens = [next(gen) for _ in range(length)]
    elapsed = time.perf_counter() - t0
    peak_rss = process.memory_info().rss / (1024 * 1024)

    try:
        model.shutdown()
    except AttributeError:
        pass
    del model
    gc.collect()
    return length / max(elapsed, 1e-6), peak_rss, [int(t) for t in tokens]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="HuggingFaceTB/SmolLM-135M")
    parser.add_argument("--length", type=int, default=16)
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    precisions = [("FP16", None), ("8-bit", 8), ("4-bit", 4)]

    for model in models:
        print(f"\n=== {model} ===")
        print(f"{'Precision':<10}{'tok/s':>10}{'Peak RSS(MB)':>14}{'Match FP16':>12}")
        results = {}
        for label, bits in precisions:
            try:
                tok_s, peak, tokens = run(model, bits, args.length)
                results[label] = tokens
                print(f"{label:<10}{tok_s:>10.2f}{peak:>14.0f}{'':>12}")
            except Exception as e:  # noqa: BLE001
                print(f"{label:<10} FAILED — {type(e).__name__}: {str(e)[:80]}")
                results[label] = None

        # Correctness vs FP16.
        ref = results.get("FP16")
        if ref is not None:
            print("\n  Correctness vs FP16:")
            for label in ["8-bit", "4-bit"]:
                if results.get(label) is not None:
                    match = results[label] == ref
                    print(f"    {label}: match={match}")


if __name__ == "__main__":
    main()