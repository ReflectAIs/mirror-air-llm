"""Correctness validation for AirLLM Adaptive (Phase 6B.7).

For each supported model, verifies:
    1. Deterministic output equivalence (original vs adaptive).
    2. KV-cache correctness (output matches reference across lengths).
    3. Causal mask correctness (implicit via output match).
    4. Long-context stability (longer generation lengths).
    5. Memory leaks across repeated generation sessions.

Usage:
    python benchmarks/validate_correctness.py --models HuggingFaceTB/SmolLM-135M
"""

from __future__ import annotations

import gc
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "air_llm"))

import mlx.core as mx
import psutil
from airllm.auto_model import AutoModel

PROMPT = "Once upon a time in a small village, there lived a curious young girl named Lily who loved exploring the forest behind her house."
LENGTHS = [16, 64, 128]


def get_reference(model_name: str, input_ids, length: int):
    """Reference token sequence from the original (config A) path."""
    model = AutoModel.from_pretrained(model_name, device="mps", adaptive_streaming=False)
    gen = model.model_generate(mx.array(input_ids), temperature=0)
    tokens = [next(gen) for _ in range(length)]
    try:
        model.shutdown()
    except AttributeError:
        pass
    del model
    gc.collect()
    return tokens


def run_adaptive(model_name: str, input_ids, length: int, window: int):
    """Adaptive token sequence for a given window size."""
    model = AutoModel.from_pretrained(
        model_name, device="mps", adaptive_streaming=True, window_size=window, auto_window=False
    )
    gen = model.model_generate(mx.array(input_ids), temperature=0)
    tokens = [next(gen) for _ in range(length)]
    try:
        model.shutdown()
    except AttributeError:
        pass
    del model
    gc.collect()
    return tokens


def check_memory_leak(model_name: str, input_ids, length: int, sessions: int = 3):
    """Run repeated sessions and check RSS does not grow unboundedly."""
    process = psutil.Process()
    gc.collect()
    baseline = process.memory_info().rss / (1024 * 1024)
    peaks = []
    for _ in range(sessions):
        model = AutoModel.from_pretrained(
            model_name, device="mps", adaptive_streaming=True, window_size=2, auto_window=False
        )
        gen = model.model_generate(mx.array(input_ids), temperature=0)
        for _ in range(length):
            next(gen)
        try:
            model.shutdown()
        except AttributeError:
            pass
        del model
        gc.collect()
        peaks.append(process.memory_info().rss / (1024 * 1024))
    return baseline, peaks


def validate_model(model_name: str):
    print(f"\n{'='*60}\nValidating {model_name}\n{'='*60}")

    probe = AutoModel.from_pretrained(model_name, device="mps", adaptive_streaming=False)
    input_ids = probe.tokenizer(PROMPT, return_tensors="np")["input_ids"]
    try:
        probe.shutdown()
    except AttributeError:
        pass
    del probe
    gc.collect()

    # 1-4. Output equivalence across lengths and windows.
    print("\n--- Output equivalence (original vs adaptive) ---")
    all_ok = True
    for length in LENGTHS:
        ref = get_reference(model_name, input_ids, length)
        for window in (1, 2, 3):
            out = run_adaptive(model_name, input_ids, length, window)
            match = out == ref
            all_ok = all_ok and match
            print(f"  length={length:4d} window={window}: match={match}")
    print(f"  ALL CORRECT: {all_ok}")

    # 5. Memory leak check.
    print("\n--- Memory leak check (repeated sessions) ---")
    baseline, peaks = check_memory_leak(model_name, input_ids, 32, sessions=3)
    print(f"  baseline RSS: {baseline:.0f} MB")
    for i, p in enumerate(peaks):
        print(f"  session {i+1} peak RSS: {p:.0f} MB")
    growth = peaks[-1] - baseline
    print(f"  net growth after 3 sessions: {growth:.0f} MB "
          f"({'LEAK SUSPECTED' if growth > 200 else 'OK'})")

    return all_ok


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="HuggingFaceTB/SmolLM-135M")
    args = parser.parse_args()
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        validate_model(m)