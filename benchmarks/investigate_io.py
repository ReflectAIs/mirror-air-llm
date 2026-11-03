"""Critical investigation: layer-load behaviour and weight I/O (Phase 6B.6).

Answers three questions:
1. Is each transformer layer loaded only once during generation (adaptive)?
2. What is the actual weight I/O per generated token?
3. Does OS filesystem caching influence the original baseline?

This runs a single model through config A (original) and config C (window 2),
instrumenting the layer-load calls to count disk reads and measure bytes read.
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
    """Total bytes of the model's split shards."""
    total = 0
    base = os.path.expanduser("~/.cache/huggingface/hub")
    for root, _, files in os.walk(base):
        if model_name.split("/")[-1] in root and "splitted_model" in root:
            for f in files:
                if f.endswith(".mlx.npz"):
                    total += os.path.getsize(os.path.join(root, f))
    return total


def run_config(config: str, window: int = 2):
    """Run one config and count layer loads + bytes read."""
    if config == "A":
        kwargs = {"adaptive_streaming": False}
    else:
        kwargs = {"adaptive_streaming": True, "window_size": window, "auto_window": False}

    model = AutoModel.from_pretrained(MODEL, device="mps", **kwargs)
    input_ids = model.tokenizer(PROMPT, return_tensors="np")["input_ids"]

    # Instrument the persister to count loads and bytes.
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

    # Restore.
    ModelPersister.get_model_persister().load_model = orig_load
    try:
        model.shutdown()
    except AttributeError:
        pass
    del model
    gc.collect()

    n_layers = 32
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
        "model_shard_bytes": total_shards,
        "full_model_loads_equivalent": load_count["bytes"] / max(total_shards, 1),
    }


if __name__ == "__main__":
    print(f"Model shard bytes: {shard_bytes(MODEL) / 1e6:.1f} MB")
    print(f"Generating {LENGTH} tokens\n")
    for cfg, win in [("A", 0), ("C", 2), ("D", 3)]:
        r = run_config(cfg, win)
        print(f"=== Config {cfg} (window {win}) ===")
        print(f"  total layer loads: {r['total_loads']}")
        print(f"  bytes read: {r['bytes_read']/1e6:.1f} MB")
        print(f"  loads per token: {r['loads_per_token']:.2f}")
        print(f"  bytes per token: {r['bytes_per_token']/1e6:.2f} MB")
        print(f"  full-model-loads equivalent: {r['full_model_loads_equivalent']:.1f}x")
        print(f"  throughput: {r['tok_per_s']:.2f} tok/s\n")