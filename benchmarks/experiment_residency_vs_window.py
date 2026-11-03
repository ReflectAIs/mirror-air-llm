"""Critical experiment: isolate cross-token residency vs intra-forward window (6B.6).

The adaptive engine combines two effects:
    A. Cross-token weight residency: loaded weights stay available across
       autoregressive generation steps (so layers are NOT reloaded per token).
    B. Intra-forward layer window: 1, 2 or 3 consecutive layers stay resident
       during a single forward pass.

This experiment isolates them by measuring layer loads and throughput for:

    * Config A (original): no residency, no window -> reloads all layers per token.
    * Config B (window 1): cross-token residency ONLY (window=1 means one layer
      resident at a time, but it persists across tokens).
    * Config C (window 2): residency + 2-layer window.
    * Config D (window 3): residency + 3-layer window.

If B ≈ C ≈ D in throughput but all >> A, then cross-token residency is the
dominant factor and the window size contributes little. If C/D > B, then the
window size adds value.

Measures: layer loads per token, disk bytes read, throughput, peak memory.
"""

from __future__ import annotations

import gc
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "air_llm"))

import mlx.core as mx
from airllm.auto_model import AutoModel

MODEL = "HuggingFaceTB/SmolLM-135M"
PROMPT = "Once upon a time in a small village, there lived a curious young girl named Lily."
LENGTH = 32


def shard_bytes(model_name: str) -> int:
    total = 0
    base = os.path.expanduser("~/.cache/huggingface/hub")
    for root, _, files in os.walk(base):
        if model_name.split("/")[-1] in root and "splitted_model" in root:
            for f in files:
                if f.endswith(".mlx.npz"):
                    total += os.path.getsize(os.path.join(root, f))
    return total


def run_config(config: str, window: int):
    if config == "A":
        kwargs = {"adaptive_streaming": False}
    else:
        kwargs = {"adaptive_streaming": True, "window_size": window, "auto_window": False}

    model = AutoModel.from_pretrained(MODEL, device="mps", **kwargs)
    input_ids = model.tokenizer(PROMPT, return_tensors="np")["input_ids"]

    from airllm.persist import ModelPersister
    orig_load = ModelPersister.get_model_persister().load_model
    load_count = {"n": 0, "bytes": 0}

    def counting_load(layer_name, path):
        load_count["n"] += 1
        fpath = os.path.join(path, layer_name + ".mlx.npz")
        if os.path.exists(fpath):
            load_count["bytes"] += os.path.getsize(fpath)
        return orig_load(layer_name, path)

    ModelPersister.get_model_persister().load_model = counting_load

    t0 = time.time()
    gen = model.model_generate(mx.array(input_ids), temperature=0)
    tokens = [next(gen) for _ in range(LENGTH)]
    elapsed = time.time() - t0

    ModelPersister.get_model_persister().load_model = orig_load
    try:
        model.shutdown()
    except AttributeError:
        pass
    del model
    gc.collect()

    total_shards = shard_bytes(MODEL)
    return {
        "config": config,
        "window": window,
        "total_loads": load_count["n"],
        "bytes_read": load_count["bytes"],
        "elapsed_s": elapsed,
        "tok_per_s": LENGTH / max(elapsed, 1e-6),
        "loads_per_token": load_count["n"] / LENGTH,
        "bytes_per_token": load_count["bytes"] / LENGTH,
        "full_model_loads_equiv": load_count["bytes"] / max(total_shards, 1),
    }


if __name__ == "__main__":
    print(f"Model shard bytes: {shard_bytes(MODEL)/1e6:.1f} MB")
    print(f"Generating {LENGTH} tokens\n")
    results = []
    for cfg, win in [("A", 0), ("B", 1), ("C", 2), ("D", 3)]:
        r = run_config(cfg, win)
        results.append(r)
        print(f"=== Config {cfg} (window {win}) ===")
        print(f"  total layer loads: {r['total_loads']}")
        print(f"  loads per token: {r['loads_per_token']:.2f}")
        print(f"  bytes read: {r['bytes_read']/1e6:.1f} MB ({r['bytes_per_token']/1e6:.2f} MB/token)")
        print(f"  full-model-loads equivalent: {r['full_model_loads_equiv']:.1f}x")
        print(f"  throughput: {r['tok_per_s']:.2f} tok/s\n")

    # Isolation analysis.
    a = results[0]
    b, c, d = results[1], results[2], results[3]
    print("=== Isolation analysis ===")
    print(f"Cross-token residency benefit (A vs B): {a['tok_per_s']:.2f} -> {b['tok_per_s']:.2f} tok/s "
          f"({(b['tok_per_s']/a['tok_per_s']-1)*100:.0f}% faster)")
    print(f"Window 1->2 benefit (B vs C): {b['tok_per_s']:.2f} -> {c['tok_per_s']:.2f} tok/s "
          f"({(c['tok_per_s']/b['tok_per_s']-1)*100:.0f}% faster)")
    print(f"Window 2->3 benefit (C vs D): {c['tok_per_s']:.2f} -> {d['tok_per_s']:.2f} tok/s "
          f"({(d['tok_per_s']/c['tok_per_s']-1)*100:.0f}% faster)")
    print(f"Loads/token: A={a['loads_per_token']:.1f} B={b['loads_per_token']:.1f} "
          f"C={c['loads_per_token']:.1f} D={d['loads_per_token']:.1f}")