"""Quick end-to-end test of AirLLM Adaptive on a small Llama model.

Runs the same model through:
  A. Original single-layer MLX path (adaptive_streaming=False).
  B. Adaptive window size 2.
  C. Adaptive window size 3.
  D. Adaptive auto window.

and prints measured metrics. Uses a small Llama-architecture model so it runs
quickly on Apple Silicon.
"""

import gc
import sys
import time

sys.path.insert(0, "air_llm")

from airllm.auto_model import AutoModel

MODEL = "HuggingFaceTB/SmolLM-135M"
PROMPT = "Once upon a time"
MAX_NEW_TOKENS = 16


def run(name, **kwargs):
    gc.collect()
    t0 = time.time()
    model = AutoModel.from_pretrained(MODEL, device="mps", **kwargs)
    init_time = time.time() - t0

    # The MLX path expects a 2D (batch, seq_len) token array, not a string.
    input_ids = model.tokenizer(PROMPT, return_tensors="np")["input_ids"]

    # The MLX path splits/loads in __init__; generation is the timed phase.
    t2 = time.time()
    output = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS)
    gen_time = time.time() - t2

    tok_per_s = MAX_NEW_TOKENS / max(gen_time, 1e-6)
    print(f"\n=== {name} ===")
    print(f"  init: {init_time:.2f}s  gen: {gen_time:.2f}s  {tok_per_s:.2f} tok/s")
    print(f"  output: {str(output)[:120]!r}")
    try:
        model.shutdown()
    except AttributeError:
        pass
    del model
    gc.collect()
    return tok_per_s


# Reference output from the original single-layer path (run first).
REFERENCE = {}


def run_reference():
    global REFERENCE
    gc.collect()
    model = AutoModel.from_pretrained(MODEL, device="mps", adaptive_streaming=False)
    input_ids = model.tokenizer(PROMPT, return_tensors="np")["input_ids"]
    output = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS)
    REFERENCE["tokens"] = list(output)
    try:
        model.shutdown()
    except AttributeError:
        pass
    del model
    gc.collect()
    return output


if __name__ == "__main__":
    # Reference output from the original single-layer path.
    ref = run_reference()
    print(f"\n[REFERENCE output: {str(ref)[:120]!r}]")

    # Adaptive configs, each compared against the reference for correctness.
    results = {}
    for name, kwargs in [
        ("B_adaptive_window_2", dict(adaptive_streaming=True, window_size=2, auto_window=False)),
        ("C_adaptive_window_3", dict(adaptive_streaming=True, window_size=3, auto_window=False)),
        ("D_adaptive_auto", dict(adaptive_streaming=True, window_size=2, auto_window=True)),
    ]:
        tok_per_s = run(name, **kwargs)
        results[name] = tok_per_s

    # Correctness check: compare token sequences against the reference.
    print("\n=== Correctness vs original ===")
    for name in results:
        # Re-run to capture tokens for comparison.
        gc.collect()
        model = AutoModel.from_pretrained(MODEL, device="mps",
                                          adaptive_streaming=True,
                                          window_size=2 if name != "C_adaptive_window_3" else 3,
                                          auto_window=(name == "D_adaptive_auto"))
        input_ids = model.tokenizer(PROMPT, return_tensors="np")["input_ids"]
        out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS)
        match = list(out) == REFERENCE["tokens"]
        print(f"  {name}: match={match}")
        try:
            model.shutdown()
        except AttributeError:
            pass
        del model
        gc.collect()