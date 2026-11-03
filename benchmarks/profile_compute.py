"""Profile the MLX compute path (Phase 7.2).

Non-invasive profiling: times the generation phases (prompt processing vs
per-token generation) and measures disk I/O time by instrumenting the persister
(plain Python, safe to wrap). Compute time = total - I/O time.

This avoids wrapping MLX engine methods (which breaks MLX's lazy-evaluation
stream context).

Usage:
    python benchmarks/profile_compute.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --length 32
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "air_llm"))

import mlx.core as mx
from airllm.auto_model import AutoModel

PROMPT = "Once upon a time in a small village, there lived a curious young girl named Lily."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM-135M")
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--window", type=int, default=2)
    args = parser.parse_args()

    # Instrument the persister (plain Python, safe to wrap) to measure I/O time.
    from airllm.persist import ModelPersister
    orig_load = ModelPersister.get_model_persister().load_model
    io_time = {"t": 0.0, "n": 0}

    def timed_load(layer_name, path):
        t0 = time.perf_counter()
        state = orig_load(layer_name, path)
        io_time["t"] += time.perf_counter() - t0
        io_time["n"] += 1
        return state

    ModelPersister.get_model_persister().load_model = timed_load

    model = AutoModel.from_pretrained(
        args.model, device="mps", adaptive_streaming=True,
        window_size=args.window, auto_window=False,
    )
    input_ids = model.tokenizer(PROMPT, return_tensors="np")["input_ids"]

    # Time the full generation.
    t_total0 = time.perf_counter()
    gen = model.model_generate(mx.array(input_ids), temperature=0)
    tokens = [next(gen) for _ in range(args.length)]
    total = time.perf_counter() - t_total0

    # Capture layer count before deleting the model.
    n_layers = getattr(model, "model_args", None)
    n_layers = n_layers.n_layers if n_layers else 32

    # Restore persister.
    ModelPersister.get_model_persister().load_model = orig_load
    try:
        model.shutdown()
    except AttributeError:
        pass
    del model
    gc.collect()
    compute = max(total - io_time["t"], 0.0)
    print(f"\nModel: {args.model} ({n_layers} layers)")
    print(f"Generated {args.length} tokens in {total:.2f}s ({args.length/total:.2f} tok/s)\n")
    print(f"{'Component':<24}{'Cumulative(s)':>14}{'Calls':>8}{'% of wall':>12}")
    print("-" * 62)
    print(f"{'disk I/O (load_model)':<24}{io_time['t']:>14.3f}{io_time['n']:>8}{io_time['t']/total*100:>11.1f}%")
    print(f"{'compute (est.)':<24}{compute:>14.3f}{'':>8}{compute/total*100:>11.1f}%")
    print("-" * 62)
    print(f"Per-token: total={total/args.length:.3f}s, "
          f"io={io_time['t']/args.length:.3f}s, compute={compute/args.length:.3f}s")
    print(f"\nI/O is {io_time['t']/total*100:.1f}% of wall time; "
          f"compute is {compute/total*100:.1f}%.")


if __name__ == "__main__":
    main()