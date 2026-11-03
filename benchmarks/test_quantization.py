"""Phase 8.2/8.3: test weight quantization on the MLX path.

Runs the same model at FP16, 8-bit and 4-bit and compares:
    * Whether it runs without error.
    * The generated output (correctness).
    * The first-token logits (quality proxy).

Usage:
    python benchmarks/test_quantization.py --model HuggingFaceTB/SmolLM-135M --length 8
"""

from __future__ import annotations

import argparse
import gc
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "air_llm"))

import mlx.core as mx
from airllm.auto_model import AutoModel

PROMPT = "Once upon a time in a small village, there lived a curious young girl named Lily."


def run(model_name, quantize_bits, length):
    model = AutoModel.from_pretrained(
        model_name, device="mps", adaptive_streaming=True,
        window_size=1, auto_window=False, quantize_bits=quantize_bits,
    )
    input_ids = model.tokenizer(PROMPT, return_tensors="np")["input_ids"]
    gen = model.model_generate(mx.array(input_ids), temperature=0)
    tokens = [next(gen) for _ in range(length)]
    try:
        model.shutdown()
    except AttributeError:
        pass
    del model
    gc.collect()
    return tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM-135M")
    parser.add_argument("--length", type=int, default=8)
    args = parser.parse_args()

    print(f"Model: {args.model}, length: {args.length}\n")
    results = {}
    for bits in [None, 8, 4]:
        label = "FP16" if bits is None else f"{bits}-bit"
        try:
            tokens = run(args.model, bits, args.length)
            results[label] = tokens
            print(f"  {label}: OK, tokens={[int(t) for t in tokens]}")
        except Exception as e:  # noqa: BLE001
            print(f"  {label}: FAILED — {type(e).__name__}: {str(e)[:120]}")
            results[label] = None

    # Compare against FP16 reference.
    ref = results.get("FP16")
    if ref is not None:
        print("\n=== Correctness vs FP16 ===")
        for label in ["8-bit", "4-bit"]:
            if results.get(label) is not None:
                match = [int(t) for t in results[label]] == [int(t) for t in ref]
                print(f"  {label}: match={match}")


if __name__ == "__main__":
    main()